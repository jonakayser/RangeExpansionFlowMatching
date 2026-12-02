"""Extract front rings from segmented label images.

This is the single entry point for turning *any* image of a colony (Eden
lattice, agent-based simulation, segmented microscopy frame) into the ring
representation, so simulated and real data go through identical code.

Method
------
For each angular bin we cast ``supersample`` rays from a fixed colony centre and
march outwards in steps of ``dr`` pixels, looking up labels by nearest-neighbour
sampling (labels are categorical, so no interpolation). Along each ray:

* the **front radius** is the outermost occupied sample (plus half a step),
* the **resistant fraction** counts resistant vs. occupied samples within
  ``band_depth`` of the front,
* **gaps** of at least ``min_gap`` empty length between occupied stretches mean
  the ray crosses the front more than once (fold-over).

Bin values aggregate their rays: radius = mean, fraction = pooled counts
(so a sector narrower than a bin yields a fractional value), crossings = max.

Units: ``cell_width_px`` converts pixels to cell widths. ``band_depth`` and
``min_gap`` are given in cell widths; the returned radius is in cell widths.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import numba as nb
import numpy as np

from ..data.format import RingTrajectory
from ..labels import EMPTY, RESISTANT, SENSITIVE


@dataclass
class RingFrame:
    fraction: np.ndarray  # (N,) float32
    radius: np.ndarray  # (N,) float32, cell widths
    n_crossings: np.ndarray  # (N,) uint8


# --------------------------------------------------------------------- helpers
def n_bins_for_radius(r_max: float, cell_width: float = 1.0, multiple: int = 64) -> int:
    """Number of bins so one bin is about one cell wide at radius ``r_max``.

    Rounded up to a multiple of ``multiple`` (handy for U-Net down-sampling).
    """
    n = math.ceil(2 * math.pi * r_max / cell_width)
    return int(math.ceil(n / multiple) * multiple)


def labels_from_masks(sensitive: np.ndarray, resistant: np.ndarray) -> np.ndarray:
    """Combine two binary segmentation masks into a label image.

    Pixels marked in both masks are labelled resistant, so overlaps never
    erase the minority population.
    """
    sensitive = np.asarray(sensitive, dtype=bool)
    resistant = np.asarray(resistant, dtype=bool)
    if sensitive.shape != resistant.shape:
        raise ValueError("mask shapes differ")
    labels = np.full(sensitive.shape, EMPTY, dtype=np.int8)
    labels[sensitive] = SENSITIVE
    labels[resistant] = RESISTANT
    return labels


def estimate_center(labels: np.ndarray) -> np.ndarray:
    """Centroid (row, col) of occupied pixels.

    Use this on the *first* frame of a movie and keep the centre fixed for all
    frames; re-centring per frame would inject spurious radius changes.
    """
    rows, cols = np.nonzero(np.asarray(labels) != EMPTY)
    if rows.size == 0:
        raise ValueError("image contains no occupied pixels")
    return np.array([rows.mean(), cols.mean()])


# ----------------------------------------------------------------- core kernel
@nb.njit(cache=True)
def _sample(labels, cy, cx, c, s, r, h, w):
    y = int(math.floor(cy + r * s + 0.5))
    x = int(math.floor(cx + r * c + 0.5))
    if 0 <= y < h and 0 <= x < w:
        return labels[y, x]
    return 0


@nb.njit(cache=True)
def _scan_rays(labels, cy, cx, angles, dr, r_scan, band, min_gap, fold_depth):
    n_rays = angles.shape[0]
    h, w = labels.shape
    i_top = int(r_scan / dr)
    r_front = np.zeros(n_rays)
    n_occ = np.zeros(n_rays, dtype=np.int64)
    n_res = np.zeros(n_rays, dtype=np.int64)
    n_gaps = np.zeros(n_rays, dtype=np.int64)
    min_gap_steps = max(1, int(math.ceil(min_gap / dr)))
    fold_steps = -1 if fold_depth < 0 else int(math.ceil(fold_depth / dr))
    for k in range(n_rays):
        c = math.cos(angles[k])
        s = math.sin(angles[k])
        # pass 1: outermost occupied sample, searching inwards from r_scan
        last_occ = -1
        for i in range(i_top, -1, -1):
            if _sample(labels, cy, cx, c, s, i * dr, h, w) != 0:
                last_occ = i
                break
        if last_occ < 0:
            r_front[k] = np.nan
            continue
        r_front[k] = (last_occ + 0.5) * dr  # midway to the first empty sample
        # pass 2: gaps between occupied stretches (fold-over), up to fold_depth behind the front
        i_lo = 0 if fold_steps < 0 else max(0, last_occ - fold_steps)
        seen_occ = False
        run_empty = 0
        gaps = 0
        for i in range(i_lo, last_occ + 1):
            if _sample(labels, cy, cx, c, s, i * dr, h, w) != 0:
                if seen_occ and run_empty >= min_gap_steps:
                    gaps += 1
                seen_occ = True
                run_empty = 0
            else:
                run_empty += 1
        n_gaps[k] = gaps
        # pass 3: composition of the band behind the front
        i0 = max(0, int(math.ceil((last_occ * dr - band) / dr)))
        occ_count = 0
        res_count = 0
        for i in range(i0, last_occ + 1):
            lab = _sample(labels, cy, cx, c, s, i * dr, h, w)
            if lab != 0:
                occ_count += 1
                if lab == 2:
                    res_count += 1
        n_occ[k] = occ_count
        n_res[k] = res_count
    return r_front, n_occ, n_res, n_gaps


def ray_angles(n_bins: int, supersample: int) -> np.ndarray:
    """Angles of all rays, bin-major: ray j of bin k sits at (k + (j+0.5)/ss)/N turns."""
    k = np.arange(n_bins)[:, None]
    j = np.arange(supersample)[None, :]
    return (2 * np.pi * (k + (j + 0.5) / supersample) / n_bins).ravel()


def default_supersample(n_bins: int, r_max_px: float, ray_spacing_px: float = 0.5) -> int:
    """Rays per bin so neighbouring rays are <= ``ray_spacing_px`` apart at ``r_max_px``."""
    return max(1, math.ceil(2 * math.pi * r_max_px / (n_bins * ray_spacing_px)))


# ------------------------------------------------------------------ public API
def extract_ring(
    labels: np.ndarray,
    center: Sequence[float],
    n_bins: int,
    *,
    cell_width_px: float = 1.0,
    band_depth: float = 3.0,
    min_gap: float = 2.0,
    supersample: int | None = None,
    dr: float = 0.25,
    fold_depth: float | None = None,
) -> RingFrame:
    """Extract one ring from a label image.

    Parameters
    ----------
    labels : (H, W) int array with codes from :mod:`refm.labels`.
    center : (row, col) of the colony centre in pixels (keep fixed per movie).
    n_bins : number of angular bins.
    cell_width_px : pixels per cell width.
    band_depth : depth (cell widths) of the band behind the front used for the
        resistant fraction.
    min_gap : minimum empty stretch (cell widths) along a ray that counts as a
        fold-over gap; smaller gaps are treated as front roughness.
    supersample : rays per bin; default chooses <= 0.5 px ray spacing at the
        farthest image corner.
    dr : radial sampling step in pixels.
    fold_depth : look for fold-over gaps only this far (cell widths) behind the
        front; None searches the whole ray. Limiting it makes large images much
        faster, since the colony interior is skipped.
    """
    labels = np.ascontiguousarray(labels, dtype=np.int8)
    if labels.ndim != 2:
        raise ValueError("labels must be a 2D image")
    cy, cx = float(center[0]), float(center[1])
    h, w = labels.shape
    r_scan = math.hypot(max(cy, h - 1 - cy), max(cx, w - 1 - cx)) + 1.0
    rows, cols = np.nonzero(labels)
    if rows.size:
        # no occupied sample lies beyond the farthest occupied pixel (+ rounding)
        r_far = float(np.sqrt((rows - cy) ** 2 + (cols - cx) ** 2).max()) + 1.5
        r_scan = min(r_scan, r_far)
    if supersample is None:
        supersample = default_supersample(n_bins, r_scan)
    angles = ray_angles(n_bins, supersample)
    r_front, n_occ, n_res, n_gaps = _scan_rays(
        labels, cy, cx, angles, dr, r_scan, band_depth * cell_width_px, min_gap * cell_width_px,
        -1.0 if fold_depth is None else fold_depth * cell_width_px,
    )
    r_front = r_front.reshape(n_bins, supersample)
    n_occ = n_occ.reshape(n_bins, supersample).sum(axis=1)
    n_res = n_res.reshape(n_bins, supersample).sum(axis=1)
    n_gaps = n_gaps.reshape(n_bins, supersample).max(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(n_occ > 0, n_res / np.maximum(n_occ, 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bins stay NaN
        radius = np.nanmean(r_front, axis=1)
    return RingFrame(
        fraction=fraction.astype(np.float32),
        radius=(radius / cell_width_px).astype(np.float32),
        n_crossings=np.minimum(1 + n_gaps, 255).astype(np.uint8),
    )


def extract_movie(
    frames: Iterable[np.ndarray],
    times: Sequence[float],
    treatment_on: Sequence[bool],
    n_bins: int,
    *,
    center: Sequence[float] | None = None,
    meta: dict | None = None,
    **kwargs,
) -> RingTrajectory:
    """Extract a :class:`RingTrajectory` from a sequence of label images.

    If ``center`` is None it is estimated from the first frame and then kept
    fixed. Extra keyword arguments go to :func:`extract_ring`.
    """
    fractions, radii, crossings = [], [], []
    for i, labels in enumerate(frames):
        if center is None:
            center = estimate_center(labels)
        ring = extract_ring(labels, center, n_bins, **kwargs)
        fractions.append(ring.fraction)
        radii.append(ring.radius)
        crossings.append(ring.n_crossings)
    meta = dict(meta or {})
    meta.setdefault("extraction", {k: v for k, v in kwargs.items()})
    return RingTrajectory(
        fraction=np.stack(fractions),
        radius=np.stack(radii),
        n_crossings=np.stack(crossings),
        time=np.asarray(times, dtype=np.float64)[: len(fractions)],
        treatment_on=np.asarray(treatment_on, dtype=bool)[: len(fractions)],
        center=np.asarray(center, dtype=np.float64),
        meta=meta,
    )
