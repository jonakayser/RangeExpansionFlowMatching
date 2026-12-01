"""A physics baseline the flow model has to beat: sector boundaries as random walkers.

Each resistant sector is an angular interval. Over a step of Δt:

* every bin advances radially with the speed of its type, v = f v_R + (1 - f) v_S,
  where v_S is set to 0 for the treated share of the interval (sensitive arrest),
* each sector edge moves sideways into the slower type with speed α·sqrt(|v_R² - v_S²|)
  (the Korolev geometry of a faster strain expanding at an inflating front),
  plus Brownian noise with lateral diffusion constant D (cells² per step),
* edges are angles, so lateral displacements are divided by the front radius,
* a sector whose edges cross dies; overlapping sectors merge.

The speeds are read from the growth of the previous interval (the same information
the flow model gets), and α and D are fitted to the training rings by
:func:`fit_boundary_walk`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .data.format import RingTrajectory
from .ml.data import interval_treatment, treatment_plan_of
from .stats import sector_edges, sector_runs, track_sectors


@dataclass
class BoundaryWalk:
    alpha: float = 1.0
    diffusion: float = 1.0  # cells^2 per step

    def to_dict(self):
        return {"alpha": self.alpha, "diffusion": self.diffusion}


def type_speeds(f: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """(v_S, v_R): growth per step of sensitive and resistant bins (NaN if a type is absent)."""
    f = np.nan_to_num(np.asarray(f, float))
    g = np.asarray(g, float)
    w_r, w_s = f.sum(), (1 - f).sum()
    v_r = float((f * g).sum() / w_r) if w_r > 0.5 else np.nan
    v_s = float(((1 - f) * g).sum() / w_s) if w_s > 0.5 else np.nan
    return v_s, v_r


def _render(edges: np.ndarray, n: int) -> np.ndarray:
    """Resistant fraction per bin from sector intervals in turns (may wrap)."""
    f = np.zeros(n)
    grid = np.arange(n + 1) / n
    for left, right in edges:
        if right - left >= 1:
            return np.ones(n)
        for lo, hi in ((left, right),) if 0 <= left and right <= 1 else _split(left, right):
            f += np.clip(np.minimum(grid[1:], hi) - np.maximum(grid[:-1], lo), 0, None) * n
    return np.clip(f, 0, 1)


def _split(left, right):
    left, right = left % 1.0, right % 1.0
    if left <= right:
        return [(left, right)]
    return [(left, 1.0), (0.0, right)]


def _merge(edges: list[list[float]]) -> list[list[float]]:
    """Drop dead sectors and merge overlapping ones. Edges in turns; left edges are wrapped to [0, 1)."""
    iv = [[left % 1.0, left % 1.0 + (right - left)] for left, right in edges if right > left]
    if any(r - l >= 1.0 for l, r in iv):
        return [[0.0, 1.0]]
    iv.sort(key=lambda e: e[0])
    merged: list[list[float]] = []
    for left, right in iv:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    while len(merged) > 1 and merged[-1][1] >= merged[0][0] + 1.0:  # last one wraps onto the first
        first = merged.pop(0)
        merged[-1][1] = max(merged[-1][1], first[1] + 1.0)
    if merged and merged[-1][1] - merged[-1][0] >= 1.0:
        return [[0.0, 1.0]]
    return merged


def rollout_boundary_walk(params: BoundaryWalk, f0, r0, g0, t0: float, plan: np.ndarray, t_end: float, dt: int,
                          members: int, seed: int = 0) -> list[RingTrajectory]:
    """Ensemble of boundary-walk futures, same interface as the flow model's rollouts."""
    rng = np.random.default_rng(seed)
    n = len(f0)
    v_s0, v_r0 = type_speeds(f0, g0)
    if not np.isfinite(v_s0):
        v_s0 = v_r0
    if not np.isfinite(v_r0):
        v_r0 = v_s0
    # growth of the previous interval may already be under treatment: recover untreated S speed if possible
    share0, _, _ = interval_treatment(plan, int(t0) - dt, dt)
    if share0 > 0.5:
        v_s0 = np.nan
    out = []
    for m in range(members):
        edges = [list(e) for e in sector_edges(f0)]
        r = np.asarray(r0, float).copy()
        f = np.asarray(f0, float).copy()
        t = float(t0)
        frames_f, frames_r, times, treat = [f.copy()], [r.copy()], [t], [bool(plan[min(int(t), len(plan) - 1)])]
        while t + dt <= t_end + 1e-9:
            share, _, _ = interval_treatment(plan, int(t), int(dt))
            v_s_untreated = v_s0 if np.isfinite(v_s0) else v_r0
            v_s = v_s_untreated * (1 - share)
            v_r = v_r0
            r_mean = max(float(np.mean(r)), 1.0)
            lateral = params.alpha * np.sqrt(abs(v_r**2 - v_s**2)) * dt
            sign = 1.0 if v_r > v_s else -1.0
            sd = np.sqrt(2 * params.diffusion * dt)
            new = []
            for left, right in edges:
                if right - left >= 1.0:
                    new.append([0.0, 1.0])
                    continue
                dl = (-sign * lateral + sd * rng.standard_normal()) / (2 * np.pi * r_mean)
                dr_ = (sign * lateral + sd * rng.standard_normal()) / (2 * np.pi * r_mean)
                new.append([left + dl, right + dr_])
            edges = _merge(new)
            f = _render(np.asarray(edges).reshape(-1, 2), n)
            r = r + dt * (f * v_r + (1 - f) * v_s)
            t += dt
            frames_f.append(f.copy())
            frames_r.append(r.copy())
            times.append(t)
            treat.append(bool(plan[min(int(t), len(plan) - 1)]))
        out.append(RingTrajectory(fraction=np.stack(frames_f), radius=np.stack(frames_r), time=np.asarray(times),
                                  treatment_on=np.asarray(treat),
                                  meta={"source": "boundary_walk", "member": m, **params.to_dict()}))
    return out


def fit_boundary_walk(trajectories: Sequence[RingTrajectory], max_pairs: int = 20000) -> BoundaryWalk:
    """Fit α and D from width changes of sectors that persist unchanged between consecutive frames.

    For a sector of width w (cells, inflation removed by comparing angular widths at the
    radius of the earlier frame) over Δt: E[Δw] = 2 α sign(v_R - v_S) sqrt|v_R² - v_S²| Δt and
    Var[Δw] = 4 D Δt (two independent edges). Speeds come from the previous interval.
    """
    xs, ys, var_terms = [], [], []
    for tr in trajectories:
        plan = treatment_plan_of(tr)
        lineage = track_sectors(tr)
        for k in range(1, tr.n_frames - 1):
            dt = float(tr.time[k + 1] - tr.time[k])
            g_prev = (tr.radius[k] - tr.radius[k - 1]) / float(tr.time[k] - tr.time[k - 1])
            v_s, v_r = type_speeds(tr.fraction[k], g_prev)
            if not (np.isfinite(v_s) and np.isfinite(v_r)):
                continue
            share, _, _ = interval_treatment(plan, int(tr.time[k]), int(dt))
            share_prev, _, _ = interval_treatment(plan, int(tr.time[k - 1]), int(tr.time[k] - tr.time[k - 1]))
            if share > 0 or share_prev > 0:  # fit on untreated intervals; treatment enters through v_S
                continue
            # one-to-one continuations: a sector at k+1 with exactly one ancestor, which has no other descendant
            runs_k = sector_runs(tr.fraction[k])
            runs_k1 = sector_runs(tr.fraction[k + 1])
            if len(runs_k) < 1 or len(runs_k) == 1 and runs_k[0][1] == tr.n_bins:
                continue
            anc_sets = lineage[k + 1]
            prev_sets = lineage[k]
            for j, anc in enumerate(anc_sets):
                matches = [i for i, s in enumerate(prev_sets) if s == anc]
                if len(matches) != 1 or sum(1 for s in anc_sets if s == anc) != 1:
                    continue
                w0 = _width(tr.fraction[k], tr.radius[k], runs_k[matches[0]])
                # remove inflation: compare angular widths, measured at the radius of frame k
                w1 = _width(tr.fraction[k + 1], tr.radius[k + 1], runs_k1[j]) * (
                    np.mean(tr.radius[k]) / np.mean(tr.radius[k + 1]))
                u = np.sign(v_r - v_s) * np.sqrt(abs(v_r**2 - v_s**2))
                xs.append(2 * u * dt)
                ys.append(w1 - w0)
                var_terms.append(4 * dt)
            if len(xs) >= max_pairs:
                break
    xs, ys, var_terms = map(np.asarray, (xs, ys, var_terms))
    if xs.size < 10:
        return BoundaryWalk()
    alpha = float(np.sum(xs * ys) / np.sum(xs * xs))
    resid = ys - alpha * xs
    diffusion = float(np.mean(resid**2 / var_terms))
    return BoundaryWalk(alpha=max(alpha, 0.0), diffusion=max(diffusion, 1e-3))


def _width(f, r, run):
    n = len(f)
    s, length = run
    idx = np.arange(s - 1, s + length + 1) % n
    f = np.nan_to_num(np.asarray(f, float))
    return float(np.sum(f[idx] * 2 * np.pi * np.asarray(r, float)[idx] / n))
