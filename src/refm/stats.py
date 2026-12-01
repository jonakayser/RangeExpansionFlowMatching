"""Biological statistics of ring trajectories (simulated, generated or real).

Everything works on the ring representation only, so the same numbers can be
computed for simulator runs, model rollouts and real movies:

* sectors: resistant runs along the ring (count, widths in cells, sub-bin edges)
* sector fates: tracking sectors through time by overlap (survival, extinction)
* front shape: roughness, bulging, radius growth
* treatment response: resistant takeover time after treatment onset
* ensemble comparison: 1-Wasserstein distance, coverage of prediction intervals
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .data.format import RingTrajectory


# ------------------------------------------------------------------ sectors
def sector_runs(fraction: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Resistant runs on a circular ring: list of (start bin, length in bins).

    A bin counts as resistant when ``fraction > threshold``. A run crossing bin 0
    is reported once, starting at its first bin. A fully resistant ring is one
    run of length N starting at 0.
    """
    f = np.nan_to_num(np.asarray(fraction, dtype=float), nan=0.0)
    b = f > threshold
    n = b.size
    if b.all():
        return [(0, n)]
    if not b.any():
        return []
    starts = np.flatnonzero(b & ~np.roll(b, 1))
    ends = np.flatnonzero(b & ~np.roll(b, -1))  # last bin of each run
    runs = []
    for s in starts:
        e = ends[np.searchsorted(ends, s) % len(ends)]
        runs.append((int(s), int((e - s) % n + 1)))
    return runs


def sector_edges(fraction: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Sub-bin sector edges in turns (fractions of 2π), shape (n_sectors, 2): (left, right).

    The resistant share of the bins just outside a run is added to its width,
    so a boundary inside a bin is placed by that bin's fraction.
    """
    f = np.nan_to_num(np.asarray(fraction, dtype=float), nan=0.0)
    n = f.size
    out = []
    for s, length in sector_runs(f, threshold):
        if length == n:
            out.append((0.0, 1.0))
            continue
        left = s - f[(s - 1) % n]
        right = s + length + f[(s + length) % n]
        out.append((left / n, right / n))
    return np.asarray(out, dtype=float).reshape(-1, 2)


def sector_widths(fraction: np.ndarray, radius: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Arc widths of the resistant sectors in cell widths (resistant mass of each run)."""
    f = np.nan_to_num(np.asarray(fraction, dtype=float), nan=0.0)
    r = np.asarray(radius, dtype=float)
    n = f.size
    arc = 2 * np.pi * r / n  # arc length of each bin
    widths = []
    for s, length in sector_runs(f, threshold):
        idx = np.arange(s - 1, s + length + 1) % n if length < n else np.arange(n)
        widths.append(float(np.sum(f[idx] * arc[idx])))
    return np.asarray(widths)


def sector_count(fraction: np.ndarray, threshold: float = 0.5) -> int:
    return len(sector_runs(fraction, threshold))


# ------------------------------------------------------------ sector fates
def track_sectors(traj: RingTrajectory, threshold: float = 0.5, tolerance: int = 1) -> list[list[frozenset]]:
    """Follow resistant sectors through time by bin overlap.

    Returns ``lineage[t]``: for every run of frame ``t`` (in :func:`sector_runs`
    order) the set of frame-0 sectors it descends from. Merged sectors carry the
    union; a run that overlaps nothing in the previous frame (within
    ``tolerance`` bins) gets an empty set.
    """
    lineage: list[list[frozenset]] = []
    prev_owner = None  # bin -> run index in the previous frame (-1: none)
    prev_sets: list[frozenset] = []
    n = traj.n_bins
    for t in range(traj.n_frames):
        runs = sector_runs(traj.fraction[t], threshold)
        owner = np.full(n, -1, dtype=np.int64)
        sets = []
        for k, (s, length) in enumerate(runs):
            owner[np.arange(s, s + length) % n] = k
            if prev_owner is None:
                sets.append(frozenset([k]))
                continue
            near = prev_owner[np.arange(s - tolerance, s + length + tolerance) % n]
            anc = set()
            for j in np.unique(near[near >= 0]):
                anc |= prev_sets[j]
            sets.append(frozenset(anc))
        lineage.append(sets)
        prev_owner, prev_sets = owner, sets
    return lineage


def sector_survival(traj: RingTrajectory, threshold: float = 0.5) -> np.ndarray:
    """(T, n_initial) bool: initial sector j still reaches the front at frame t (alone or merged)."""
    lineage = track_sectors(traj, threshold)
    n0 = len(lineage[0]) if lineage else 0
    alive = np.zeros((traj.n_frames, n0), dtype=bool)
    for t, sets in enumerate(lineage):
        for anc in sets:
            alive[t, list(anc)] = True
    return alive


# ---------------------------------------------------------------- front shape
def roughness(radius: np.ndarray) -> float:
    """Standard deviation of r(θ) around its mean (cell widths)."""
    r = np.asarray(radius, dtype=float)
    return float(np.nanstd(r))


def bulge(radius: np.ndarray) -> float:
    """Max minus mean front radius (cell widths)."""
    r = np.asarray(radius, dtype=float)
    return float(np.nanmax(r) - np.nanmean(r))


def radius_spectrum(radius: np.ndarray) -> np.ndarray:
    """Amplitude of the Fourier modes of r(θ) - mean (index = angular mode number)."""
    r = np.asarray(radius, dtype=float)
    r = r - np.nanmean(r)
    return np.abs(np.fft.rfft(np.nan_to_num(r))) * 2 / r.size


# ----------------------------------------------------------- treatment
def treatment_onset(traj: RingTrajectory) -> float:
    """Time of the first frame with treatment on (NaN if never)."""
    on = np.flatnonzero(traj.treatment_on)
    return float(traj.time[on[0]]) if on.size else np.nan


def takeover_time(traj: RingTrajectory, level: float = 0.9) -> float:
    """Time from treatment onset until the mean resistant fraction at the front reaches ``level``.

    NaN if never treated or never reached. Linear interpolation between frames.
    """
    t0 = treatment_onset(traj)
    if np.isnan(t0):
        return np.nan
    f = np.nanmean(traj.fraction, axis=1)
    after = traj.time >= t0
    t, ff = traj.time[after], f[after]
    hit = np.flatnonzero(ff >= level)
    if hit.size == 0:
        return np.nan
    i = hit[0]
    if i == 0:
        return 0.0
    ta, tb, fa, fb = t[i - 1], t[i], ff[i - 1], ff[i]
    return float(ta + (level - fa) / (fb - fa) * (tb - ta) - t0)


# ---------------------------------------------------------------- summaries
@dataclass
class TrajectorySummary:
    time: np.ndarray
    resistant_fraction: np.ndarray  # mean over bins
    sector_count: np.ndarray
    mean_radius: np.ndarray
    roughness: np.ndarray
    bulge: np.ndarray
    fold_fraction: np.ndarray
    takeover_time: float
    surviving_initial_sectors: np.ndarray  # count over time


def summarize(traj: RingTrajectory, threshold: float = 0.5) -> TrajectorySummary:
    alive = sector_survival(traj, threshold) if traj.n_frames else np.zeros((0, 0), bool)
    return TrajectorySummary(
        time=traj.time.copy(),
        resistant_fraction=np.nanmean(traj.fraction, axis=1),
        sector_count=np.array([sector_count(f, threshold) for f in traj.fraction]),
        mean_radius=np.nanmean(traj.radius, axis=1),
        roughness=np.array([roughness(r) for r in traj.radius]),
        bulge=np.array([bulge(r) for r in traj.radius]),
        fold_fraction=traj.fold_fraction,
        takeover_time=takeover_time(traj),
        surviving_initial_sectors=alive.sum(axis=1),
    )


# ---------------------------------------------------------- ensembles
def wasserstein1(a: Sequence[float], b: Sequence[float]) -> float:
    """1-Wasserstein distance between two empirical 1D distributions (NaNs dropped)."""
    a = np.sort(np.asarray(a, dtype=float)[np.isfinite(a)])
    b = np.sort(np.asarray(b, dtype=float)[np.isfinite(b)])
    if a.size == 0 or b.size == 0:
        return np.nan
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, grid[:-1], side="right") / a.size
    fb = np.searchsorted(b, grid[:-1], side="right") / b.size
    return float(np.sum(np.abs(fa - fb) * np.diff(grid)))


def interval_coverage(truth: Sequence[float], ensembles: Sequence[Sequence[float]], level: float = 0.8) -> float:
    """Share of true values inside the central ``level`` interval of their ensemble."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    hits = []
    for y, ens in zip(truth, ensembles):
        ens = np.asarray(ens, dtype=float)
        ens = ens[np.isfinite(ens)]
        if not np.isfinite(y) or ens.size == 0:
            continue
        lo, hi = np.quantile(ens, [lo_q, hi_q])
        hits.append(lo <= y <= hi)
    return float(np.mean(hits)) if hits else np.nan


def rank_histogram(truth: Sequence[float], ensembles: Sequence[Sequence[float]], seed: int = 0) -> np.ndarray:
    """Rank of each true value within its ensemble (ties broken at random); flat = calibrated."""
    rng = np.random.default_rng(seed)
    ranks = []
    for y, ens in zip(truth, ensembles):
        ens = np.asarray(ens, dtype=float)
        below = np.sum(ens < y)
        ties = np.sum(ens == y)
        ranks.append(below + rng.integers(0, ties + 1))
    return np.asarray(ranks)
