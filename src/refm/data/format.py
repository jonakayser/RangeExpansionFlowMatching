"""Ring trajectory data format shared by simulations and real movies.

A *ring* describes the colony front at one time point as ``n_bins`` angular bins.
Bin ``k`` covers angles ``[2*pi*k/n_bins, 2*pi*(k+1)/n_bins)``, measured from the
image +x axis (column direction) towards +y (row direction).

Per bin and frame we store

* ``fraction``    - resistant fraction of the occupied area in a band of fixed
                    depth behind the front, in [0, 1] (NaN if undefined),
* ``radius``      - front radius r(theta) in cell widths,
* ``n_crossings`` - how often a ray in this bin crosses the front (1 = simple
                    radial front, >1 = fold-over / overhang).

On disk, a dataset is one HDF5 file::

    /                          attrs: format, version, channels, length_unit, ...
    /trajectories/000000/      attrs: center, meta (JSON)
        fraction     (T, N) float32
        radius       (T, N) float32
        n_crossings  (T, N) uint8
        time         (T,)   float64
        treatment_on (T,)   bool

Trajectories may have different lengths T but share the same ``n_bins`` N.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

FORMAT_NAME = "refm-rings"
FORMAT_VERSION = 1
CHANNELS = ("resistant_fraction", "radius")


@dataclass
class RingTrajectory:
    """Front rings of one colony over time."""

    fraction: np.ndarray  # (T, N) float32
    radius: np.ndarray  # (T, N) float32, cell widths
    time: np.ndarray  # (T,) float64
    treatment_on: np.ndarray  # (T,) bool
    n_crossings: np.ndarray | None = None  # (T, N) uint8
    center: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # (row, col) px
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fraction = np.asarray(self.fraction, dtype=np.float32)
        self.radius = np.asarray(self.radius, dtype=np.float32)
        self.time = np.asarray(self.time, dtype=np.float64)
        self.treatment_on = np.asarray(self.treatment_on, dtype=bool)
        if self.n_crossings is None:
            self.n_crossings = np.ones(self.fraction.shape, dtype=np.uint8)
        self.n_crossings = np.asarray(self.n_crossings, dtype=np.uint8)
        self.center = np.asarray(self.center, dtype=np.float64)
        self.validate()

    # ------------------------------------------------------------------ shape
    @property
    def n_frames(self) -> int:
        return self.fraction.shape[0]

    @property
    def n_bins(self) -> int:
        return self.fraction.shape[1]

    @property
    def ring(self) -> np.ndarray:
        """Stacked state, shape (T, 2, N) with channel order :data:`CHANNELS`."""
        return np.stack([self.fraction, self.radius], axis=1)

    # ------------------------------------------------------- derived quantities
    @property
    def time_since_treatment(self) -> np.ndarray:
        """Time since the most recent switch-on of treatment.

        NaN while treatment is off. The switch-on time is the first frame with
        treatment on, unless ``meta["t_treatment"]`` gives the exact onset and
        it falls between that frame and the previous one (simulations know the
        exact switch time; frames only sample it).
        """
        out = np.full(self.n_frames, np.nan)
        t_exact = self.meta.get("t_treatment")
        onset = np.nan
        prev_on, prev_t = False, -np.inf
        for i, (t, on) in enumerate(zip(self.time, self.treatment_on)):
            if on and not prev_on:
                onset = t
                if t_exact is not None and prev_t < t_exact <= t:
                    onset = float(t_exact)
            if on:
                out[i] = t - onset
            prev_on, prev_t = bool(on), t
        return out

    @property
    def fold_fraction(self) -> np.ndarray:
        """Fraction of bins per frame where the radial parametrisation fails."""
        return (self.n_crossings > 1).mean(axis=1)

    # -------------------------------------------------------------- utilities
    def validate(self) -> None:
        t, n = self.fraction.shape if self.fraction.ndim == 2 else (None, None)
        if self.fraction.ndim != 2:
            raise ValueError(f"fraction must be (T, N), got {self.fraction.shape}")
        for name in ("radius", "n_crossings"):
            arr = getattr(self, name)
            if arr.shape != (t, n):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(t, n)}")
        for name in ("time", "treatment_on"):
            arr = getattr(self, name)
            if arr.shape != (t,):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(t,)}")
        if t > 1 and np.any(np.diff(self.time) <= 0):
            raise ValueError("time must be strictly increasing")
        f = self.fraction[np.isfinite(self.fraction)]
        if f.size and (f.min() < 0 or f.max() > 1):
            raise ValueError("fraction must lie in [0, 1]")

    def pool(self, n_bins: int) -> "RingTrajectory":
        """Coarsen to ``n_bins`` (a divisor of the current count) by averaging neighbouring bins.

        The resistant fraction is averaged, so sectors narrower than a coarse bin
        survive as fractional values; radius is averaged, crossings take the max.
        """
        if self.n_bins % n_bins:
            raise ValueError(f"{n_bins} does not divide {self.n_bins}")
        k = self.n_bins // n_bins
        if k == 1:
            return self
        T = self.n_frames
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                frac = np.nanmean(self.fraction.reshape(T, n_bins, k), axis=2)
                rad = np.nanmean(self.radius.reshape(T, n_bins, k), axis=2)
        return RingTrajectory(
            fraction=frac, radius=rad, n_crossings=self.n_crossings.reshape(T, n_bins, k).max(axis=2),
            time=self.time.copy(), treatment_on=self.treatment_on.copy(), center=self.center.copy(),
            meta=dict(self.meta, pooled_from=self.n_bins),
        )

    def slice_frames(self, start: int = 0, stop: int | None = None) -> "RingTrajectory":
        s = slice(start, stop)
        return RingTrajectory(
            fraction=self.fraction[s],
            radius=self.radius[s],
            time=self.time[s],
            treatment_on=self.treatment_on[s],
            n_crossings=self.n_crossings[s],
            center=self.center.copy(),
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------- I/O
def save_rings(
    path: str | Path,
    trajectories: Iterable[RingTrajectory],
    attrs: dict[str, Any] | None = None,
    *,
    length_unit: str = "cell_width",
    time_unit: str = "simulation",
) -> None:
    """Write trajectories to an HDF5 file (overwrites)."""
    trajectories = list(trajectories)
    if not trajectories:
        raise ValueError("no trajectories to save")
    n_bins = {tr.n_bins for tr in trajectories}
    if len(n_bins) != 1:
        raise ValueError(f"all trajectories must share n_bins, got {sorted(n_bins)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format"] = FORMAT_NAME
        f.attrs["version"] = FORMAT_VERSION
        f.attrs["channels"] = json.dumps(CHANNELS)
        f.attrs["n_bins"] = n_bins.pop()
        f.attrs["length_unit"] = length_unit
        f.attrs["time_unit"] = time_unit
        f.attrs["attrs"] = json.dumps(attrs or {})
        grp = f.create_group("trajectories")
        comp = dict(compression="gzip", compression_opts=4)
        for i, tr in enumerate(trajectories):
            g = grp.create_group(f"{i:06d}")
            g.create_dataset("fraction", data=tr.fraction, **comp)
            g.create_dataset("radius", data=tr.radius, **comp)
            g.create_dataset("n_crossings", data=tr.n_crossings, **comp)
            g.create_dataset("time", data=tr.time)
            g.create_dataset("treatment_on", data=tr.treatment_on)
            g.attrs["center"] = tr.center
            g.attrs["meta"] = json.dumps(tr.meta)


def load_rings(path: str | Path) -> tuple[list[RingTrajectory], dict[str, Any]]:
    """Read a ring dataset. Returns (trajectories, file attributes)."""
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT_NAME:
            raise ValueError(f"{path} is not a {FORMAT_NAME} file")
        version = int(f.attrs["version"])
        if version > FORMAT_VERSION:
            raise ValueError(f"file version {version} is newer than supported {FORMAT_VERSION}")
        file_attrs = {
            "n_bins": int(f.attrs["n_bins"]),
            "channels": tuple(json.loads(f.attrs["channels"])),
            "length_unit": str(f.attrs["length_unit"]),
            "time_unit": str(f.attrs["time_unit"]),
            **json.loads(f.attrs["attrs"]),
        }
        trajectories = []
        for key in sorted(f["trajectories"]):
            g = f["trajectories"][key]
            trajectories.append(
                RingTrajectory(
                    fraction=g["fraction"][()],
                    radius=g["radius"][()],
                    n_crossings=g["n_crossings"][()],
                    time=g["time"][()],
                    treatment_on=g["treatment_on"][()],
                    center=g.attrs["center"],
                    meta=json.loads(g.attrs["meta"]),
                )
            )
    return trajectories, file_attrs
