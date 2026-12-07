"""Benchmark metrics: how close is a predicted ensemble to the simulator ensemble?

Everything is computed at the suite's evaluation resolution (``eval_bins``) on the
suite's output times. The simulator ensemble is split into two halves to measure the
*noise floor*: the score two independent simulator ensembles of half the size get
against each other. A method cannot meaningfully beat it.

Headline metrics (per case; lower is better):

* ``final_fraction_w1``  W1 distance of the mean resistant fraction at the last time
* ``takeover_w1``        W1 distance of the time from onset to 90 % resistant (treated cases;
                         members that never reach it count as reaching it at the horizon)
* ``survival_brier``     mean squared difference of per-sector survival probabilities
                         (sectors at the start that still reach the front at the end)
* ``radius_drift``       |mean front radius of the method - of the simulator| at the last time (cells)

Supporting diagnostics: W1 over time of resistant fraction, sector count, mean radius,
roughness and bulge; 80 % interval coverage and rank histogram of the final fraction;
artefacts (share of fractional bins, sectors appearing from nothing).

``sector_births`` is the rate of resistant sectors that appear with no resistant bin on or next
to them in the previous frame, per 100 steps and colony. The simulator has its own small rate
(mutation is off, but thin sectors cross the 50 % threshold), so compare a method with
``sector_births`` of the reference, not with zero.
"""

from __future__ import annotations

import numpy as np

from .. import stats
from ..data.format import RingTrajectory

HEADLINE = ("final_fraction_w1", "takeover_w1", "survival_brier", "radius_drift")
SERIES = ("resistant_fraction", "sector_count", "mean_radius", "roughness", "bulge")


def _series(trajs: list[RingTrajectory]) -> dict[str, np.ndarray]:
    out = {k: [] for k in SERIES}
    for tr in trajs:
        out["resistant_fraction"].append(np.nanmean(tr.fraction, axis=1))
        out["sector_count"].append([stats.sector_count(f) for f in tr.fraction])
        out["mean_radius"].append(np.nanmean(tr.radius, axis=1))
        out["roughness"].append([stats.roughness(r) for r in tr.radius])
        out["bulge"].append([stats.bulge(r) for r in tr.radius])
    return {k: np.asarray(v, float) for k, v in out.items()}


def _takeover(trajs: list[RingTrajectory], onset: int | None, level: float = 0.9) -> np.ndarray:
    """Steps from onset until the mean fraction reaches ``level``; horizon if never."""
    if onset is None:
        return np.full(len(trajs), np.nan)
    vals = []
    for tr in trajs:
        f = np.nanmean(tr.fraction, axis=1)
        after = tr.time >= onset
        t, ff = tr.time[after], f[after]
        hit = np.flatnonzero(ff >= level)
        if hit.size == 0:
            vals.append(float(tr.time[-1] - onset))
        elif hit[0] == 0:
            vals.append(0.0)
        else:
            i = hit[0]
            vals.append(float(t[i - 1] + (level - ff[i - 1]) / (ff[i] - ff[i - 1]) * (t[i] - t[i - 1]) - onset))
    return np.asarray(vals)


def _survival(trajs: list[RingTrajectory]) -> np.ndarray:
    alive = [stats.sector_survival(tr)[-1] for tr in trajs]
    n = max((a.size for a in alive), default=0)
    if n == 0 or any(a.size != n for a in alive):
        return np.zeros(0)
    return np.mean(np.stack(alive), axis=0)


def _spurious(trajs: list[RingTrajectory]) -> float:
    """Mean number of sector runs per trajectory and frame with no ancestor at the start."""
    counts = []
    for tr in trajs:
        lineage = stats.track_sectors(tr)
        counts.append(np.mean([sum(1 for s in sets if not s) for sets in lineage[1:]]) if len(lineage) > 1 else 0.0)
    return float(np.mean(counts))


def birth_rate(trajs: list[RingTrajectory], threshold: float = 0.5, tolerance: int = 1) -> float:
    """Resistant runs with no resistant bin within ``tolerance`` bins in the previous frame, per 100 steps."""
    rates = []
    for tr in trajs:
        b = np.nan_to_num(np.asarray(tr.fraction, float), nan=0.0) > threshold
        near = b.copy()
        for d in range(1, tolerance + 1):
            near |= np.roll(b, d, axis=1) | np.roll(b, -d, axis=1)
        n = sum(1 for k in range(1, tr.n_frames) for s, length in stats.sector_runs(tr.fraction[k], threshold)
                if not near[k - 1, np.arange(s, s + length) % tr.n_bins].any())
        span = float(tr.time[-1] - tr.time[0])
        rates.append(100.0 * n / span if span > 0 else 0.0)
    return float(np.mean(rates))


def _fractional(trajs: list[RingTrajectory]) -> float:
    f = np.concatenate([tr.fraction[1:].ravel() for tr in trajs])
    return float(np.mean((f > 0.05) & (f < 0.95)))


def _w1_series(a: np.ndarray, b: np.ndarray) -> list[float]:
    return [stats.wasserstein1(a[:, k], b[:, k]) for k in range(a.shape[1])]


def compare(sim: list[RingTrajectory], pred: list[RingTrajectory], onset: int | None) -> dict:
    """Headline metrics and diagnostics for one case (both ensembles at the same resolution and times)."""
    S, P = _series(sim), _series(pred)
    s_take, p_take = _takeover(sim, onset), _takeover(pred, onset)
    s_surv, p_surv = _survival(sim), _survival(pred)
    out = {
        "final_fraction_w1": stats.wasserstein1(S["resistant_fraction"][:, -1], P["resistant_fraction"][:, -1]),
        "takeover_w1": stats.wasserstein1(s_take, p_take) if onset is not None else None,
        "survival_brier": float(np.mean((s_surv - p_surv) ** 2)) if s_surv.size and s_surv.size == p_surv.size else None,
        "radius_drift": float(abs(P["mean_radius"][:, -1].mean() - S["mean_radius"][:, -1].mean())),
        "radius_bias": float(P["mean_radius"][:, -1].mean() - S["mean_radius"][:, -1].mean()),
        "w1_series": {k: _w1_series(S[k], P[k]) for k in SERIES},
        "mean_series": {k: P[k].mean(0).tolist() for k in SERIES},
        "q10_series": {k: np.quantile(P[k], 0.1, 0).tolist() for k in SERIES},
        "q90_series": {k: np.quantile(P[k], 0.9, 0).tolist() for k in SERIES},
        "coverage80_final_fraction": stats.interval_coverage(
            S["resistant_fraction"][:, -1], [P["resistant_fraction"][:, -1]] * len(sim), 0.8),
        "ranks_final_fraction": stats.rank_histogram(
            S["resistant_fraction"][:, -1], [P["resistant_fraction"][:, -1]] * len(sim)).tolist(),
        "takeover_mean": float(np.mean(p_take)) if onset is not None else None,
        "survival": p_surv.tolist(),
        "fractional_bins": _fractional(pred),
        "spurious_sectors": _spurious(pred),
        "sector_births": birth_rate(pred),
    }
    return out


def reference(sim: list[RingTrajectory], onset: int | None) -> dict:
    """Simulator statistics and the noise floor (half ensemble against half ensemble)."""
    S = _series(sim)
    half = len(sim) // 2
    floor = compare(sim[:half], sim[half:], onset)
    take = _takeover(sim, onset)
    return {
        "time": sim[0].time.tolist(),
        "mean_series": {k: S[k].mean(0).tolist() for k in SERIES},
        "q10_series": {k: np.quantile(S[k], 0.1, 0).tolist() for k in SERIES},
        "q90_series": {k: np.quantile(S[k], 0.9, 0).tolist() for k in SERIES},
        "takeover_mean": float(np.mean(take)) if onset is not None else None,
        "survival": _survival(sim).tolist(),
        "fractional_bins": _fractional(sim),
        "spurious_sectors": _spurious(sim),
        "sector_births": birth_rate(sim),
        "floor": {k: floor[k] for k in HEADLINE},
    }


def case_groups(cases: dict[str, dict], ids=None) -> dict[str, list[str]]:
    """Case ids by group: all, fitness stratum, treated / untreated, resistance favoured / costly."""
    ids = list(cases if ids is None else ids)
    groups = {"all": ids}
    for cid in ids:
        c = cases[cid]
        groups.setdefault(c["stratum"], []).append(cid)
        groups.setdefault("treated" if c["onset"] is not None else "untreated", []).append(cid)
        groups.setdefault("resistant favoured" if c["fitness"] < 0 else "resistant costly", []).append(cid)
    return groups


def summarize(per_case: dict[str, dict], cases: dict[str, dict], floors: dict[str, dict],
              sim_births: dict[str, float] | None = None) -> dict:
    """Mean headline metrics overall and by stratum / treatment, with the matching noise floors
    (and the simulator's sector-birth rate, if ``sim_births`` per case is given)."""
    out = {}
    for g, ids in case_groups(cases, per_case).items():
        row = {"n": len(ids)}
        for m in HEADLINE:
            vals = [per_case[i][m] for i in ids if per_case[i][m] is not None]
            fl = [floors[i][m] for i in ids if floors[i][m] is not None]
            row[m] = float(np.mean(vals)) if vals else None
            row[m + "_floor"] = float(np.mean(fl)) if fl else None
        cov = [per_case[i]["coverage80_final_fraction"] for i in ids]
        row["coverage80"] = float(np.nanmean(cov)) if cov else None
        row["fractional_bins"] = float(np.mean([per_case[i]["fractional_bins"] for i in ids]))
        row["spurious_sectors"] = float(np.mean([per_case[i]["spurious_sectors"] for i in ids]))
        births = [per_case[i].get("sector_births") for i in ids]
        row["sector_births"] = float(np.mean(births)) if None not in births else None
        if sim_births is not None:
            row["sector_births_sim"] = float(np.mean([sim_births[i] for i in ids]))
        out[g] = row
    return out
