"""Visualise the whole-trajectory model's sampling: noise flowing into a future kymograph.

``denoising_path`` runs the kymograph flow model on a benchmark case and decodes every
intermediate state x_t into resistant fractions and front radii. ``colony_image`` turns
past rings plus (intermediate) future rings into a picture of the colony, so the same
moment can be shown as a kymograph (time x angle) and as a colony.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bench.build import load_case
from .data.format import RingTrajectory
from .ml.data import Encoding

SENS = np.array([65, 105, 225], float) / 255  # sensitive (wild type): royal blue
RES = np.array([218, 165, 32], float) / 255  # resistant (mutant): goldenrod
BG = np.array([0, 0, 0], float)


@dataclass
class DenoisePath:
    case: dict
    flow_t: np.ndarray  # (S,) flow time of each recorded state
    fraction: np.ndarray  # (S, M, F, N) decoded resistant fraction (unclipped noise is clipped to [0, 1])
    radius: np.ndarray  # (S, M, F, N) decoded front radius (cells)
    times: np.ndarray  # (F,) future steps
    history: RingTrajectory  # past rings at the model's resolution, up to the start
    truth: RingTrajectory  # one simulator restart at the model's resolution (start + future)
    truth_all: list  # all simulator restarts (model resolution) for spread


def denoising_path(model, cfg, suite_dir, case: dict, members: int = 4, n_steps: int = 60, seed: int = 0,
                   enc: Encoding | None = None) -> DenoisePath:
    from .ml.kymo import sample_kymo

    enc = enc or Encoding()
    hist_full, sims = load_case(suite_dir, case["case_id"])
    hist = hist_full.pool(cfg.n_bins)
    plan = np.asarray(sims[0].meta["treatment_plan"], float)
    start = float(sims[0].time[0])
    futures, path = sample_kymo(model, cfg, hist, start, plan, members, n_steps=n_steps, seed=seed, enc=enc,
                                return_path=True)
    n_valid = futures[0].n_frames - 1
    x = path[:, :, :, :n_valid]  # (S, M, 2, F, N)
    frac = np.clip((x[:, :, 0] + 1) / 2, 0, 1)
    growth = np.maximum((x[:, :, 1] + 1) * enc.growth_scale, 0.0)
    k0 = int(np.argmin(np.abs(hist.time - start)))
    r0 = hist.radius[k0]
    radius = r0[None, None, None] + np.cumsum(growth * cfg.dt, axis=2)
    times = start + cfg.dt * np.arange(1, n_valid + 1)
    sims_p = [s.pool(cfg.n_bins) for s in sims]
    idx = [int(np.argmin(np.abs(sims_p[0].time - t))) for t in np.r_[start, times]]
    t0 = sims_p[0]
    truth = RingTrajectory(fraction=t0.fraction[idx], radius=t0.radius[idx], time=t0.time[idx],
                           treatment_on=t0.treatment_on[idx], meta=t0.meta)
    keep = hist.time <= start
    history = RingTrajectory(fraction=hist.fraction[keep], radius=hist.radius[keep], time=hist.time[keep],
                             treatment_on=hist.treatment_on[keep], meta=hist.meta)
    return DenoisePath(case=case, flow_t=np.linspace(0, 1, n_steps + 1), fraction=frac, radius=radius, times=times,
                       history=history, truth=truth, truth_all=sims_p)


def colour(f: np.ndarray) -> np.ndarray:
    f = np.clip(np.nan_to_num(f), 0, 1)[..., None]
    return SENS * (1 - f) + RES * f


def colony_image(past_f, past_r, fut_f, fut_r, size: int = 400, r_max: float | None = None) -> np.ndarray:
    """RGB image (size, size, 3) of a colony from rings (each (K, N)); ring k fills the band up to radius k.

    Past and future rings are concatenated in time; radii are made non-decreasing per bin so
    every band is well defined even for noisy intermediate states.
    """
    f = np.concatenate([past_f, fut_f])
    r = np.maximum.accumulate(np.concatenate([past_r, fut_r]), axis=0)
    K, N = f.shape
    r_max = r_max or float(r.max()) * 1.03
    c = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size]
    rr = np.hypot(yy - c, xx - c) / c * r_max
    th = np.mod(np.arctan2(yy - c, xx - c), 2 * np.pi)
    b = np.minimum((th / (2 * np.pi) * N).astype(int), N - 1)
    img = np.broadcast_to(BG, (size, size, 3)).copy()
    col = colour(f)  # (K, N, 3)
    for bi in range(N):
        m = b == bi
        k = np.searchsorted(r[:, bi], rr[m])  # first ring whose radius exceeds the pixel's
        inside = k < K
        sub = img[m]
        sub[inside] = col[k[inside], bi]
        img[m] = sub
    return img


def kymo_image(f: np.ndarray) -> np.ndarray:
    """RGB image of a kymograph (rows = time, columns = angle)."""
    return colour(f)
