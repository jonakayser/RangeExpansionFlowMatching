"""Read colonies stored in the HDF5 format of the KayserLab ``spatial_prediction`` project.

That project writes three kinds of data in one layout:

* its lattice ("Eden") simulation, ``src/simulation/Simulation.py`` via ``Helper.save_hdf5``,
* the streak random-walk simulation exported "in the Eden format" (``streaksim``),
* real yeast movies, ``src/simulation/TransformYeastData.py``.

Layout::

    /<dataset>_train/  and  /<dataset>_valid/
        colony_<i>_<j>/
            colony            (T, 3, H, W) uint8, one-hot (empty, sensitive, resistant)
            save_steps        (T,)  step index of each stored frame
            treatment_plan    (S,)  treatment flag for every simulation step
            sizes, resistant_number, sensitive_number   per-step counts (not used here)
            attrs: colony_radius, colony_mixing_ratio, proliferation_rate_*, random_seed, ...

Treatment timing: in the simulation, step ``s`` (``s >= 1``) grows with
``treatment_plan[s - 1]``, and the frame at save step ``s`` is taken after step
``s``. The growth between frames ``s_k`` and ``s_{k+1}`` therefore uses
``treatment_plan[s_k : s_{k+1}]``. We set ``treatment_on[k] = treatment_plan[s_k]``:
the treatment applied from frame ``k`` on, matching the ring format's convention.
The full per-step plan is kept in ``meta["treatment_plan"]``.

Resolution: the simulation runs on a grid ``upscale_factor`` (16) times finer than
the stored 256-px images, so one image pixel spans 16 simulated cells. Lengths in
the returned rings are in those cell widths (``cells_per_px``). Because sub-pixel
detail is gone, the band depth and the minimum fold gap are given in *pixels*.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np

from ..rings.extract import extract_movie, n_bins_for_radius
from .format import RingTrajectory


def _to_python(value: Any) -> Any:
    """Turn HDF5 attribute values into JSON-serialisable Python values."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [_to_python(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    return value


def labels_from_onehot(onehot: np.ndarray) -> np.ndarray:
    """(T, 3, H, W) one-hot -> (T, H, W) int8 labels (0 empty, 1 sensitive, 2 resistant)."""
    onehot = np.asarray(onehot)
    if onehot.ndim != 4 or onehot.shape[1] != 3:
        raise ValueError(f"expected one-hot frames of shape (T, 3, H, W), got {onehot.shape}")
    if np.any(onehot.sum(axis=1) > 1):
        raise ValueError("one-hot frames have pixels with more than one class set")
    return np.argmax(onehot, axis=1).astype(np.int8)


def frame_treatment(treatment_plan: np.ndarray, save_steps: np.ndarray) -> np.ndarray:
    """Treatment applied from each stored frame on (see module docstring)."""
    plan = np.asarray(treatment_plan).astype(bool)
    steps = np.asarray(save_steps, dtype=np.int64)
    if plan.size == 0:
        return np.zeros(steps.shape, dtype=bool)
    return plan[np.clip(steps, 0, plan.size - 1)]


def iter_colonies(path: str | Path, splits: tuple[str, ...] = ("train", "valid")) -> Iterator[tuple[str, h5py.Group]]:
    """Yield ``(split, group)`` for every colony group in the file, in sorted order."""
    f = h5py.File(path, "r")
    try:
        for top in sorted(f):
            split = top.rsplit("_", 1)[-1]
            if split not in splits or not isinstance(f[top], h5py.Group):
                continue
            for name in sorted(f[top]):
                g = f[top][name]
                if isinstance(g, h5py.Group) and "colony" in g:
                    yield split, g
    finally:
        f.close()


def load_spatial_prediction(
    path: str | Path,
    n_bins: int | None = None,
    *,
    cells_per_px: float = 16.0,
    band_depth_px: float = 3.0,
    min_gap_px: float = 2.0,
    splits: tuple[str, ...] = ("train", "valid"),
    limit: int | None = None,
) -> list[RingTrajectory]:
    """Convert every colony in a spatial_prediction HDF5 file to a :class:`RingTrajectory`.

    Parameters
    ----------
    n_bins : angular bins; default is about one bin per pixel at the image edge
        (832 for 256-px images).
    cells_per_px : simulated cell widths per image pixel (the simulation's
        ``upscale_factor``; set it from the microscope calibration for real data).
    band_depth_px, min_gap_px : band behind the front for the resistant fraction
        and minimum fold gap, in pixels.
    splits : which of the ``*_train`` / ``*_valid`` groups to read.
    limit : read at most this many colonies.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        file_attrs = {k: _to_python(v) for k, v in f.attrs.items()}

    extract_kwargs = dict(
        cell_width_px=1.0 / cells_per_px,
        band_depth=band_depth_px * cells_per_px,
        min_gap=min_gap_px * cells_per_px,
    )
    trajectories = []
    for split, g in iter_colonies(path, splits):
        labels = labels_from_onehot(g["colony"][()])
        save_steps = g["save_steps"][()].astype(np.int64)
        plan = g["treatment_plan"][()].astype(np.int64) if "treatment_plan" in g else np.zeros(0, np.int64)
        if len(save_steps) != len(labels):
            raise ValueError(f"{g.name}: {len(labels)} frames but {len(save_steps)} save steps")
        if n_bins is None:
            n_bins = n_bins_for_radius(min(labels.shape[1:]) / 2)
        meta = {
            "source": "spatial_prediction",
            "simulator": file_attrs.get("simulator", g.attrs.get("simulator", "unknown")),
            "file": path.name,
            "group": g.name,
            "split": split,
            "cells_per_px": cells_per_px,
            "band_depth_px": band_depth_px,
            "min_gap_px": min_gap_px,
            "treatment_plan": plan.tolist(),
            "attrs": {k: _to_python(v) for k, v in g.attrs.items()},
            "file_attrs": file_attrs,
        }
        traj = extract_movie(
            labels,
            save_steps.astype(np.float64),
            frame_treatment(plan, save_steps),
            n_bins,
            meta=meta,
            **extract_kwargs,
        )
        trajectories.append(traj)
        if limit is not None and len(trajectories) >= limit:
            break
    return trajectories


def describe(path: str | Path) -> str:
    """Short text summary of a spatial_prediction file (groups, frames, image size)."""
    lines = []
    n = 0
    for split, g in iter_colonies(path):
        n += 1
        if n <= 3:
            shape = g["colony"].shape
            lines.append(f"{g.name}: frames {shape[0]}, image {shape[2]}x{shape[3]}, "
                         f"save steps {g['save_steps'][()].tolist()}")
    lines.append(f"{n} colonies")
    return "\n".join(lines)


__all__ = ["describe", "frame_treatment", "iter_colonies", "labels_from_onehot", "load_spatial_prediction"]
