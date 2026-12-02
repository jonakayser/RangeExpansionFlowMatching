"""Training pairs for the conditional flow-matching transition model.

State at frame k (ring with N bins): resistant fraction f_k and front radius r_k.
The model predicts the next state after Δt steps, conditioned on the current
state, the previous growth, the treatment during the interval and global scalars.

Encoding (all channels roughly in [-1, 1] or O(1)):

* target ``x1`` (2, N):  2 f_{k+Δ} - 1  and  g / G - 1, with g = (r_{k+Δ} - r_k) / Δt
  the growth per step and G a global growth scale (cells per step)
* per-bin conditioning (3, N): 2 f_k - 1, (r_k - mean r_k) / S, g_prev / G - 1
* global conditioning (5,): Δt / 8, share of treated steps in the interval,
  treatment at the start, time since treatment onset / 100 (0 if none),
  mean radius / 2000
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..data.format import RingTrajectory


@dataclass
class Encoding:
    growth_scale: float = 8.0  # cells per step
    shape_scale: float = 30.0  # cells
    radius_scale: float = 2000.0  # cells
    dt_scale: float = 8.0  # steps
    tau_scale: float = 100.0  # steps

    def encode_state(self, f, r, g_prev):
        f = np.nan_to_num(np.asarray(f, np.float32), nan=0.0)
        r = np.asarray(r, np.float32)
        return np.stack([2 * f - 1, (r - r.mean(-1, keepdims=True)) / self.shape_scale,
                         np.asarray(g_prev, np.float32) / self.growth_scale - 1], axis=-2).astype(np.float32)

    def encode_target(self, f_next, r_next, r, dt):
        f_next = np.nan_to_num(np.asarray(f_next, np.float32), nan=0.0)
        g = (np.asarray(r_next, np.float32) - np.asarray(r, np.float32)) / dt
        return np.stack([2 * f_next - 1, g / self.growth_scale - 1], axis=-2).astype(np.float32)

    def decode_target(self, x, r, dt, snap: float = 0.02):
        """(…, 2, N) model output -> (f_next, r_next, growth per step)."""
        f = np.clip((x[..., 0, :] + 1) / 2, 0, 1)
        if snap > 0:
            f = np.where(f < snap, 0.0, np.where(f > 1 - snap, 1.0, f))
        g = np.maximum((x[..., 1, :] + 1) * self.growth_scale, 0.0)
        return f, r + g * dt, g

    def encode_globals(self, dt, treat_share, treat_now, tau, mean_r):
        tau = 0.0 if tau is None or not np.isfinite(tau) else tau
        return np.array([dt / self.dt_scale, treat_share, float(treat_now), tau / self.tau_scale,
                         mean_r / self.radius_scale], dtype=np.float32)


def treatment_plan_of(traj: RingTrajectory) -> np.ndarray:
    """Per-step treatment plan (from meta, else reconstructed from frame flags)."""
    plan = traj.meta.get("treatment_plan")
    if plan is not None and len(plan):
        return np.asarray(plan, dtype=np.float32)
    steps = traj.time.astype(int)
    out = np.zeros(int(steps[-1]) + 1, np.float32)
    for k in range(len(steps) - 1):
        out[steps[k]:steps[k + 1]] = traj.treatment_on[k]
    out[steps[-1]:] = traj.treatment_on[-1]
    return out


def interval_treatment(plan: np.ndarray, t0: int, dt: int) -> tuple[float, bool, float]:
    """(share of treated steps in t0+1..t0+dt, treated at the start, steps since onset)."""
    seg = plan[min(t0, len(plan) - 1): min(t0 + dt, len(plan))]
    share = float(seg.mean()) if seg.size else float(plan[-1])
    now = bool(plan[min(t0, len(plan) - 1)])
    on = np.flatnonzero(plan[: t0 + 1] > 0)
    tau = float(t0 - on[0]) if on.size else np.nan
    return share, now, tau


@dataclass
class PairDataset:
    """All (frame k, frame k + m) pairs of a list of trajectories with regular frame spacing."""

    trajectories: Sequence[RingTrajectory]
    strides: Sequence[int] = (1, 2, 4)  # in frames
    enc: Encoding = field(default_factory=Encoding)

    def __post_init__(self):
        self.index = []
        self.plans = [treatment_plan_of(tr) for tr in self.trajectories]
        for i, tr in enumerate(self.trajectories):
            for m in self.strides:
                for k in range(1, tr.n_frames - m):
                    self.index.append((i, k, m))
        self.index = np.asarray(self.index, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def item(self, j: int, rng: np.random.Generator | None = None):
        i, k, m = self.index[j]
        tr = self.trajectories[i]
        t_prev, t0, t1 = tr.time[k - 1], tr.time[k], tr.time[k + m]
        dt = float(t1 - t0)
        g_prev = (tr.radius[k] - tr.radius[k - 1]) / float(t0 - t_prev)
        cond = self.enc.encode_state(tr.fraction[k], tr.radius[k], g_prev)
        x1 = self.enc.encode_target(tr.fraction[k + m], tr.radius[k + m], tr.radius[k], dt)
        share, now, tau = interval_treatment(self.plans[i], int(t0), int(dt))
        glob = self.enc.encode_globals(dt, share, now, tau, float(np.mean(tr.radius[k])))
        if rng is not None:  # symmetry augmentation: rotation and reflection
            shift = int(rng.integers(cond.shape[-1]))
            cond, x1 = np.roll(cond, shift, -1), np.roll(x1, shift, -1)
            if rng.random() < 0.5:
                cond, x1 = cond[..., ::-1].copy(), x1[..., ::-1].copy()
        return cond, x1, glob

    def batch(self, idx: Sequence[int], rng: np.random.Generator | None = None):
        items = [self.item(j, rng) for j in idx]
        return tuple(np.stack(z) for z in zip(*items))
