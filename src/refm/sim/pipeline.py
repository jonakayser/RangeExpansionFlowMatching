"""Simulation -> ring dataset pipeline.

Any simulator plugs in at one of two levels:

1. it produces label images  -> use :func:`refm.rings.extract_movie`
   (preferred: identical extraction for simulated and real data), or
2. it produces rings directly -> build :class:`refm.data.RingTrajectory`.

The Eden model below takes route 1.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Sequence

import numpy as np

from ..data.format import RingTrajectory
from ..rings.extract import extract_movie
from .eden import EdenParams, EdenSimulation


def simulate_eden_rings(
    params: EdenParams,
    frame_times: Sequence[float],
    n_bins: int,
    seed: int | np.random.SeedSequence | None = None,
    *,
    keep_frames: bool = False,
    extract_kwargs: dict | None = None,
) -> RingTrajectory | tuple[RingTrajectory, list[np.ndarray]]:
    """Run one Eden simulation and extract a ring at each frame time.

    Frames after the colony reaches ``params.r_max`` are dropped (with a
    warning), so the trajectory may be shorter than ``frame_times``.
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    sim = EdenSimulation(params, seed=seed)
    frames, times, treated = [], [], []
    for t in frame_times:
        sim.run_until(t)
        if sim.reached_r_max:
            warnings.warn(
                f"Eden run reached r_max={params.r_max} before t={t:g}; "
                f"keeping {len(frames)}/{len(frame_times)} frames",
                stacklevel=2,
            )
            break
        frames.append(sim.labels)
        times.append(t)
        treated.append(sim.treated)
    if not frames:
        raise RuntimeError("no frames recorded; increase r_max or lower frame times")

    seed_info = seed.entropy if isinstance(seed, np.random.SeedSequence) else seed
    meta = {
        "source": "eden",
        "params": params.to_dict(),
        "seed": seed_info if seed_info is None or isinstance(seed_info, int) else str(seed_info),
        "spawn_key": list(seed.spawn_key) if isinstance(seed, np.random.SeedSequence) else [],
    }
    if params.t_treatment is not None:
        meta["t_treatment"] = params.t_treatment
    traj = extract_movie(
        frames, times, treated, n_bins, center=sim.center, meta=meta, **(extract_kwargs or {})
    )
    return (traj, frames) if keep_frames else traj


def _worker(args):
    params, frame_times, n_bins, seed, extract_kwargs = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_eden_rings(params, frame_times, n_bins, seed, extract_kwargs=extract_kwargs)


def generate_eden_dataset(
    params_list: Sequence[EdenParams],
    frame_times: Sequence[float],
    n_bins: int,
    seed: int = 0,
    *,
    workers: int = 1,
    extract_kwargs: dict | None = None,
) -> list[RingTrajectory]:
    """Simulate one trajectory per entry of ``params_list`` (in parallel).

    Each run gets an independent child of ``SeedSequence(seed)``, so results
    do not depend on ``workers``.
    """
    seeds = np.random.SeedSequence(seed).spawn(len(params_list))
    jobs = [(p, list(frame_times), n_bins, s, extract_kwargs) for p, s in zip(params_list, seeds)]
    if workers <= 1:
        return [_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_worker, jobs))


def sample_eden_params(
    n: int,
    base: EdenParams,
    rng: np.random.Generator,
    *,
    p_resistant: tuple[float, float] | None = None,
    cost: tuple[float, float] | None = None,
    treated_fraction: float = 0.5,
    t_treatment: tuple[float, float] | None = None,
) -> list[EdenParams]:
    """Draw ``n`` parameter sets around ``base`` for a varied training set.

    Ranges are sampled uniformly. ``cost`` is the relative fitness cost of
    resistance: ``rate_resistant = rate_sensitive * (1 - cost)``. A fraction
    ``treated_fraction`` of runs is treated, at a time drawn from ``t_treatment``
    (or ``base.t_treatment`` if no range is given).
    """
    out = []
    for _ in range(n):
        kw = {}
        if p_resistant is not None:
            kw["p_resistant"] = float(rng.uniform(*p_resistant))
        if cost is not None:
            kw["rate_resistant"] = base.rate_sensitive * (1 - float(rng.uniform(*cost)))
        if rng.random() < treated_fraction:
            if t_treatment is not None:
                kw["t_treatment"] = float(rng.uniform(*t_treatment))
            elif base.t_treatment is None:
                raise ValueError("treated runs need t_treatment (range or base value)")
        else:
            kw["t_treatment"] = None
        out.append(replace(base, **kw))
    return out
