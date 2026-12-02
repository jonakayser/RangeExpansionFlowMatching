"""Port of the KayserLab/spatial_prediction lattice simulation (the project's main simulator).

Source: ``src/simulation/Simulation.py`` and ``growth_kernel.py`` of
https://github.com/KayserLab/spatial_prediction (commit 00274aa), parameters as in
its ``config/simulation.yaml``. For the same seed and parameters, :func:`simulate`
reproduces ``Simulation._simulation`` exactly: the same random draws in the same
order, so the same frames, counts, treatment plan and save steps
(``tests/test_lattice_equivalence.py`` checks this against a checkout).

Model
-----
Cells sit on a square lattice that is ``upscale_factor`` (16) times finer than the
stored ``picture_size`` (256 px) images. In every *sweep*, each front cell (one with
an empty cell among its 8 neighbours), visited in random order, picks an empty
neighbour with probability proportional to 1/distance, and divides into it with
probability ``p_S`` or ``p_R``. Under treatment, sensitive cells divide with
``treat_proliferation_rate`` (0). One simulation *step* is ``upscale_factor``
sweeps; frames are stored after selected steps.

Compared with the original, this module adds what the flow-matching project needs:
restarting replicate runs from a given state (:meth:`LatticeColony.restart`), rings
extracted from the full-resolution lattice at any step, and no dependence on torch.
The nutrient field is not ported: in the original it is disabled
(``nutrient_threshold`` 0, consumption and diffusion commented out).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numba as nb
import numpy as np

# Defaults: the 'simulation' section of spatial_prediction's config/simulation.yaml
DEFAULT_PARAMS: dict[str, Any] = {
    "num_steps": 161,
    "treat_steps": [35, 45, 55, 65, 75, 80, 85, 95, 100, 105],
    "save_step_type": "random",
    "step_distance": 10,
    "start_step": 12,
    "num_save_steps": 15,
    "min_step_distance": 2,
    "single_cell": False,
    "colony_radius_low": 35,
    "colony_radius_high": 45,
    "mixing_ratio_low": 0.70,
    "mixing_ratio_high": 0.95,
    "front_resistant_only": False,
    "picture_size": 256,
    "mutation_rate": 0.001,
    "random_mutations": False,
    "mutation_on_proliferation": False,
    "neutral_growth": False,
    "proliferation_rate_sensitive_low": 0.25,
    "proliferation_rate_sensitive_high": 0.35,
    "proliferation_rate_resistant_low": 0.25,
    "proliferation_rate_resistant_high": 0.35,
    "proliferation_ratio_low": 0.7,
    "proliferation_ratio_high": 1.3,
    "fixed_proliferation_rates": False,
    "proliferation_rate_sensitive": 0.262,
    "proliferation_rate_resistant": 0.262,
    "fixed_proliferation_ratio": False,
    "fixed_proliferation_ratio_value": -0.08,
    "nutrient_threshold": 0.0,
    "random_death": False,
    "death_rate": 0.01,
    "yeast_like": False,
    "treatment_strategy": "random",
    "treatment_delay": 75,
    "treatment_section_size": 20,
    "treatment_stop": 80,
    "treat_proliferation_rate": 0.0,
    "upscale": True,
    "upscale_factor": 16,
}


def load_config(path: str | Path, section: str = "simulation", **overrides) -> dict[str, Any]:
    """Parameters from a spatial_prediction YAML config, on top of :data:`DEFAULT_PARAMS`."""
    import yaml

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[section]
    params = dict(DEFAULT_PARAMS)
    params.update({k: v for k, v in cfg.items() if k in DEFAULT_PARAMS or k == "treatment_delay"})
    params.update(overrides)
    return params


def seed_for_run(run_id: int, colony: int = 0, core: int = 0, run_number: int = 0) -> int:
    """The seed spatial_prediction derives for colony ``colony`` of a run (``check_seeds`` off)."""
    a = (core + 1) + (run_number + 1)
    start = int(0.5 * a * (a + 1) + (run_number + 1))
    return int(f"{start}{run_id}{colony + 1}")


# ------------------------------------------------------------ ported helpers
def create_ascending_list(num_entries, start_value, end_value, min_distance, rng, max_attempts=1000):
    """``Helper.create_ascending_list`` without the treatment-anchor options."""
    if num_entries < 2:
        raise ValueError("Number of entries must be at least 2 to include both start and end values.")
    if (end_value - start_value) < (num_entries - 1) * min_distance:
        raise ValueError("Range is too small to place values with the given minimum distance.")
    result = [start_value]
    remaining = num_entries - 2
    attempts = 0
    while remaining > 0:
        if attempts >= max_attempts:
            raise RuntimeError("Exceeded maximum attempts to find a fitting value.")
        value = rng.integers(start_value + min_distance, end_value - min_distance + 1)
        if all(abs(value - x) >= min_distance for x in result):
            result.append(value)
            remaining -= 1
            attempts = 0
        else:
            attempts += 1
    result.append(end_value)
    result = sorted(result)
    if any(abs(result[i + 1] - result[i]) < min_distance for i in range(len(result) - 1)):
        raise ValueError("Unable to place all values with the given minimum distance.")
    return result


def treatment_strategy(rng, treatment_plan, num_steps, treatment_delay=None, stop=None, section_length_list=None):
    """``Simulation.treatment_strategy``: per-step treatment flags (0/1)."""
    if treatment_delay is None:
        treatment_delay = num_steps // 4
    if stop is None:
        stop = num_steps // 2
    plan = [0] * num_steps
    if treatment_plan == "given_sine":
        given, previous, counter = [], 0, 0
        for section_length in section_length_list:
            if section_length > treatment_delay:
                given.extend([counter % 2] * (section_length - previous))
                previous = section_length
                counter += 1
        if len(given) < num_steps:
            given.extend([0] * (num_steps - len(given)))
        return given
    if treatment_plan == "start_stop":
        for i in range(treatment_delay, stop):
            plan[i] = 1
        return plan
    if treatment_plan == "full":
        for i in range(treatment_delay, num_steps):
            plan[i] = 1
        return plan
    if treatment_plan == "random":
        start = 0
        for i in section_length_list:
            if (i >= treatment_delay) and (start >= treatment_delay):
                end = i + 1
                plan[start:end] = [rng.integers(0, 2)] * (end - start)
                start = end - 1
            else:
                start = treatment_delay
        plan[start:] = [rng.integers(0, 2)] * (num_steps - start)
        return plan
    if treatment_plan in ("None", None):
        return plan
    raise ValueError(f"unknown treatment strategy {treatment_plan!r}")


def front_resistant_only(colony: np.ndarray) -> np.ndarray:
    """Resistant inoculum pixels that do not touch empty space become sensitive."""
    from scipy import ndimage

    touches_empty = ndimage.binary_dilation(colony == 0, structure=np.ones((3, 3), dtype=bool))
    colony = np.copy(colony)
    colony[(colony == 2) & ~touches_empty] = 1
    return colony


def downscale(colony: np.ndarray, picture_size: int) -> np.ndarray:
    """The stored frame: PIL bilinear down-scaling of the label image, then a 2-px rim erosion."""
    from PIL import Image
    from scipy import ndimage

    img = Image.fromarray(colony.astype(np.int32))
    small = np.array(img.resize((picture_size, picture_size), resample=Image.Resampling.BILINEAR))
    small[~ndimage.binary_erosion(small != 0, structure=np.ones((3, 3)), iterations=2)] = 0
    return small


def encode(colony: np.ndarray) -> np.ndarray:
    """One-hot (3, H, W) uint8 for empty / sensitive / resistant."""
    return np.stack([(colony == i) for i in range(3)]).astype(np.uint8)


# --------------------------------------------------------- growth kernel port
_OFFSETS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]


def _choice_tables():
    cdf = np.zeros((256, 8))
    n_free = np.zeros(256, dtype=np.int64)
    offsets = np.zeros((256, 8, 2), dtype=np.int64)
    for mask in range(1, 256):
        nbh = [_OFFSETS[b] for b in range(8) if (mask >> b) & 1]
        score = np.array([1 / np.sqrt(di**2 + dj**2) for di, dj in nbh])
        score = score / np.sum(score)
        cum = score.cumsum()
        cum /= cum[-1]
        n_free[mask] = len(nbh)
        cdf[mask, : len(nbh)] = cum
        offsets[mask, : len(nbh)] = nbh
    return cdf, n_free, offsets


CHOICE_TABLES = _choice_tables()


@nb.njit(cache=True)
def _growth_sweep(colony, cells, treated, rate_s, rate_r, rate_treated, mutation_on_proliferation,
                  random_mutations, random_death, yeast_like, mutation_rate, death_rate, cdf, n_free, offsets, rng):
    """One sweep over ``cells`` in order (``growth_kernel.growth_sweep`` without nutrients)."""
    height, width = colony.shape
    n = cells.shape[0]
    kept = np.empty((n, 2), dtype=np.int64)
    new = np.empty((n, 2), dtype=np.int64)
    n_kept = 0
    for k in range(n):
        x = cells[k, 0]
        y = cells[k, 1]
        value = colony[x, y]
        front = False
        new_x = 0
        new_y = 0
        if value != 255 and x - 1 >= 0 and x + 2 <= height and y - 1 >= 0 and y + 2 <= width:
            if value == 0:
                raise ValueError("probabilities contain NaN")
            mask = 0
            bit = 0
            for i in range(x - 1, x + 2):
                for j in range(y - 1, y + 2):
                    if i == x and j == y:
                        continue
                    if colony[i, j] == 0:
                        mask |= 1 << bit
                    bit += 1
            m = n_free[mask]
            if m > 0:
                front = True
                rate = rate_s if value == 1 else rate_r
                if treated and value == 1:
                    rate = rate_treated
                u = rng.random()
                idx = 0
                while idx < m and cdf[mask, idx] <= u:
                    idx += 1
                sx = x + offsets[mask, idx, 0]
                sy = y + offsets[mask, idx, 1]
                if rng.random() < rate:
                    colony[sx, sy] = value
                    if value == 1 and mutation_on_proliferation:
                        if rng.random() < mutation_rate:
                            colony[sx, sy] = 2
                    new_x = sx
                    new_y = sy
        if front:
            kept[n_kept, 0] = x
            kept[n_kept, 1] = y
            new[n_kept, 0] = new_x
            new[n_kept, 1] = new_y
            n_kept += 1
        if random_mutations:
            if rng.random() < mutation_rate:
                colony[x, y] = 2
        if random_death:
            if rng.random() < death_rate:
                colony[x, y] = 255 if yeast_like else 0
    return kept[:n_kept], new[:n_kept]


# ------------------------------------------------------------------- colony
@dataclass
class LatticeColony:
    """One colony: full-resolution lattice, front-cell list, rates, schedule and generator."""

    params: dict[str, Any]
    rng: np.random.Generator
    colony: np.ndarray  # (L, L) uint8, L = picture_size * upscale_factor
    cells: np.ndarray  # (n, 2) int64, cells visited in the next sweep, in order
    rate_sensitive: float
    rate_resistant: float
    treatment_plan: list[int]
    save_steps: list[int]
    mixing_ratio: float
    colony_radius: float
    seed: int | None = None
    step: int = 0  # number of completed simulation steps
    history: dict[str, list] = field(default_factory=lambda: {"sizes": [], "resistant": [], "sensitive": []})

    @property
    def scale(self) -> int:
        return int(self.params["upscale_factor"]) if self.params["upscale"] else 1

    @property
    def num_steps(self) -> int:
        return int(self.params["num_steps"])

    @property
    def center(self) -> np.ndarray:
        """Inoculum centre (row, col) on the full-resolution grid."""
        c = self.params["picture_size"] // 2
        s = self.scale
        return np.array([c * s + (s - 1) / 2, c * s + (s - 1) / 2])

    # ------------------------------------------------------------- creation
    @classmethod
    def new(cls, params: dict[str, Any], seed: int) -> "LatticeColony":
        """Draw a colony exactly as ``Simulation._simulation`` does before its first step."""
        p = dict(DEFAULT_PARAMS)
        p.update(params)
        if p.get("nutrient_threshold", 0.0) > 0:
            raise NotImplementedError("the nutrient field is not ported (threshold must be <= 0)")
        rng = np.random.default_rng(np.random.PCG64(seed))
        sim_steps = int(p["num_steps"])

        if p["save_step_type"] == "random":
            save_steps, tries = None, 0
            while save_steps is None:
                try:
                    save_steps = create_ascending_list(p["num_save_steps"], p["start_step"], sim_steps - 1,
                                                       p["min_step_distance"], rng)
                except ValueError:
                    tries += 1
                    if tries > 50:
                        raise
        else:
            save_steps = list(range(p["start_step"], sim_steps, p["step_distance"]))
        save_steps = [int(s) for s in save_steps]

        # inoculum
        mixing_ratio = rng.uniform(p["mixing_ratio_low"], p["mixing_ratio_high"])
        colony_radius = rng.uniform(p["colony_radius_low"], p["colony_radius_high"])
        n = int(p["picture_size"])
        colony = np.zeros((n, n), dtype=np.uint8)
        if p["single_cell"]:
            colony[n // 2, n // 2] = 1
        else:
            ii, jj = np.mgrid[:n, :n]
            disk = np.sqrt((ii - n // 2) ** 2 + (jj - n // 2) ** 2) <= colony_radius
            u = rng.random(int(disk.sum()))  # row-major, like the original double loop
            colony[disk] = np.where(u < mixing_ratio, 1, 2).astype(np.uint8)
            if p.get("front_resistant_only", False):
                colony = front_resistant_only(colony)
            if p["upscale"]:
                colony = np.kron(colony, np.ones((p["upscale_factor"], p["upscale_factor"]), dtype=np.uint8))

        delay = min(save_steps, key=lambda t: abs(t - p["treatment_delay"]))
        stop = min(save_steps, key=lambda t: abs(t - p["treatment_stop"]))
        plan = treatment_strategy(rng, p["treatment_strategy"], sim_steps, delay, stop, save_steps)
        plan = [int(v) for v in plan]

        cells = np.transpose(np.nonzero(np.isin(colony, [1, 2]))).astype(np.int64)
        order = np.arange(len(cells))
        rng.shuffle(order)  # same draws as shuffling the list of cells
        cells = cells[order]

        if p["neutral_growth"]:
            r = rng.uniform(p["proliferation_rate_sensitive_low"], p["proliferation_rate_sensitive_high"])
            rate_s = rate_r = r
        elif p["fixed_proliferation_rates"]:
            rate_s, rate_r = p["proliferation_rate_sensitive"], p["proliferation_rate_resistant"]
        elif p["fixed_proliferation_ratio"]:
            rate_r = rng.uniform(p["proliferation_rate_resistant_low"], p["proliferation_rate_resistant_high"])
            rate_s = rate_r * (p["fixed_proliferation_ratio_value"] + 1)
        elif rng.random() < 0.5:
            diff = rng.uniform(p["proliferation_ratio_low"], p["proliferation_ratio_high"])
            rate_r = rng.uniform(p["proliferation_rate_resistant_low"], p["proliferation_rate_resistant_high"])
            rate_s = rate_r * diff
        else:
            diff = rng.uniform(p["proliferation_ratio_low"], p["proliferation_ratio_high"])
            rate_s = rng.uniform(p["proliferation_rate_sensitive_low"], p["proliferation_rate_sensitive_high"])
            rate_r = rate_s / diff

        return cls(params=p, rng=rng, colony=colony, cells=cells, rate_sensitive=float(rate_s),
                   rate_resistant=float(rate_r), treatment_plan=plan, save_steps=save_steps,
                   mixing_ratio=float(mixing_ratio), colony_radius=float(colony_radius), seed=seed)

    def restart(self, seed: int, treatment_plan: Sequence[int] | None = None) -> "LatticeColony":
        """Independent replicate continuing from the current state with a fresh generator.

        The lattice, rates, step and (unless given) treatment plan are copied; the
        front-cell order is reshuffled with the new generator.
        """
        rng = np.random.default_rng(np.random.PCG64(seed))
        order = np.arange(len(self.cells))
        rng.shuffle(order)
        return LatticeColony(
            params=dict(self.params), rng=rng, colony=self.colony.copy(), cells=self.cells[order].copy(),
            rate_sensitive=self.rate_sensitive, rate_resistant=self.rate_resistant,
            treatment_plan=list(treatment_plan) if treatment_plan is not None else list(self.treatment_plan),
            save_steps=list(self.save_steps), mixing_ratio=self.mixing_ratio, colony_radius=self.colony_radius,
            seed=seed, step=self.step, history=copy.deepcopy(self.history),
        )

    # ------------------------------------------------------------- dynamics
    def treated_in_step(self, step: int) -> bool:
        """Treatment used while running step ``step`` (0-based), as in the original loop."""
        return bool(self.treatment_plan[step - 1]) if step > 0 else False

    def sweep(self, treated: bool) -> None:
        p = self.params
        cdf, n_free, offsets = CHOICE_TABLES
        kept, new = _growth_sweep(
            self.colony, self.cells, treated, self.rate_sensitive, self.rate_resistant,
            float(p["treat_proliferation_rate"]), bool(p["mutation_on_proliferation"]),
            bool(p["random_mutations"]), bool(p["random_death"]), bool(p["yeast_like"]),
            float(p["mutation_rate"]), float(p["death_rate"]), cdf, n_free, offsets, self.rng,
        )
        cells = np.concatenate((kept, new))
        _, first = np.unique(cells[:, 0] * self.colony.shape[1] + cells[:, 1], return_index=True)
        cells = cells[np.sort(first)]
        order = np.arange(len(cells))
        self.rng.shuffle(order)
        self.cells = cells[order]

    def run_step(self) -> None:
        """Run one simulation step (``upscale_factor`` sweeps)."""
        treated = self.treated_in_step(self.step)
        for _ in range(self.scale):
            self.sweep(treated)
        self.step += 1

    def frame(self) -> np.ndarray:
        """The stored-resolution label image (as saved by the original)."""
        if self.params["upscale"]:
            return downscale(self.colony, int(self.params["picture_size"]))
        return self.colony.astype(np.int32)

    def treatment_from_now(self) -> bool:
        """Treatment of the next step (convention of the ring format)."""
        return self.treated_in_step(self.step) if self.step < self.num_steps else bool(self.treatment_plan[-1])


# --------------------------------------------------------------- full run
@dataclass
class LatticeResult:
    """Output of :func:`simulate` in spatial_prediction's per-colony format, plus rings."""

    data: dict[str, Any]  # keys as in Simulation._simulation's output dicts
    full_rings: Any = None  # RingTrajectory from the full-resolution lattice (or None)
    final: LatticeColony | None = None


def simulate(
    params: dict[str, Any],
    seed: int,
    *,
    ring_steps: Sequence[int] | str | None = "save",
    n_bins: int | None = None,
    band_depth: float = 3.0,
    min_gap: float = 2.0,
    frames: bool = True,
    keep_final: bool = False,
    extract_kwargs: dict | None = None,
) -> LatticeResult:
    """Run one colony like ``Simulation._simulation`` (one colony, one core).

    Parameters
    ----------
    ring_steps : steps after which a ring is extracted from the full-resolution
        lattice: ``"save"`` (the save steps), ``"all"``, a list of steps, or None.
    n_bins : bins of the full-resolution rings (default: one cell per bin at the
        edge of the grid).
    frames : also produce the stored frames and per-step counts (needs Pillow and
        SciPy, and costs one down-scaling per step).
    extract_kwargs : extra arguments for :func:`refm.rings.extract_ring`
        (e.g. ``fold_depth``).
    """
    from ..data.format import RingTrajectory
    from ..rings.extract import extract_ring, n_bins_for_radius

    col = LatticeColony.new(params, seed)
    p = col.params
    if ring_steps == "save":
        ring_steps = set(col.save_steps)
    elif ring_steps == "all":
        ring_steps = set(range(col.num_steps))
    else:
        ring_steps = set(ring_steps or [])
    if n_bins is None:
        n_bins = n_bins_for_radius(col.colony.shape[0] / 2)

    stored, sizes, res_n, sen_n = [], [], [], []
    rings, ring_t, ring_treat = [], [], []
    for step in range(col.num_steps):
        col.run_step()  # this is step `step`; the frame below is taken after it
        if frames:
            small = col.frame()
            if step in col.save_steps:
                stored.append(encode(small))
            sizes.append(np.count_nonzero(small))
            res_n.append(np.count_nonzero(small == 2))
            sen_n.append(np.count_nonzero(small == 1))
        if step in ring_steps:
            r = extract_ring(col.colony, col.center, n_bins, band_depth=band_depth, min_gap=min_gap,
                             **(extract_kwargs or {}))
            rings.append(r)
            ring_t.append(step)
            ring_treat.append(col.treatment_from_now())

    data = {
        "colony": np.stack(stored) if stored else np.zeros((0, 3, p["picture_size"], p["picture_size"]), np.uint8),
        "treatment_plan": list(col.treatment_plan),
        "sizes": np.asarray(sizes, dtype=float),
        "save_steps": list(col.save_steps),
        "random_seeds": [seed],
        "resistant_number": np.asarray(res_n, dtype=float),
        "sensitive_number": np.asarray(sen_n, dtype=float),
        "mixing_ratio": col.mixing_ratio,
        "colony_radius": col.colony_radius,
        "proliferation_rate_sensitive": col.rate_sensitive,
        "proliferation_rate_resistant": col.rate_resistant,
    }
    traj = None
    if rings:
        traj = RingTrajectory(
            fraction=np.stack([r.fraction for r in rings]),
            radius=np.stack([r.radius for r in rings]),
            n_crossings=np.stack([r.n_crossings for r in rings]),
            time=np.asarray(ring_t, dtype=float),
            treatment_on=np.asarray(ring_treat, dtype=bool),
            center=col.center,
            meta={
                "source": "lattice",
                "simulator": "spatial_prediction lattice (refm.sim.lattice port)",
                "seed": seed,
                "treatment_plan": list(col.treatment_plan),
                "save_steps": list(col.save_steps),
                "attrs": {
                    "proliferation_rate_sensitive": col.rate_sensitive,
                    "proliferation_rate_resistant": col.rate_resistant,
                    "proliferation_difference": col.rate_sensitive / col.rate_resistant - 1.0,
                    "colony_mixing_ratio": col.mixing_ratio,
                    "colony_radius": col.colony_radius,
                },
                "params": {k: v for k, v in p.items() if isinstance(v, (int, float, str, bool, type(None)))},
                "band_depth": band_depth,
                "min_gap": min_gap,
            },
        )
    return LatticeResult(data=data, full_rings=traj, final=col if keep_final else None)


# ------------------------------------------------------- spatial_prediction export
_FILE_ATTR_KEYS = ["num_steps", "single_cell", "mutation_rate", "random_mutations", "mutation_on_proliferation",
                   "nutrient_threshold", "random_death", "death_rate", "yeast_like", "treatment_strategy",
                   "treat_proliferation_rate", "front_resistant_only"]


def write_spatial_prediction(path: str | Path, train: Sequence[dict], valid: Sequence[dict] = (),
                             params: dict[str, Any] | None = None, sequence_name: str = "colony") -> None:
    """Write colonies in spatial_prediction's HDF5 layout (``Helper.save_hdf5``).

    ``train`` / ``valid`` are lists of the dicts in :attr:`LatticeResult.data`.
    Groups are ``<file stem>_train/<sequence_name>_0_<j>``, as written by one core.
    """
    import datetime

    import h5py

    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.name.split(".")[0]
    with h5py.File(path, "w") as f:
        f.attrs["picture size"] = str(p["picture_size"]).encode("utf-8")
        f.attrs["creation datetime"] = str(datetime.datetime.now()).encode("utf-8")
        f.attrs["train_split"] = len(train) / max(1, len(train) + len(valid))
        for k in _FILE_ATTR_KEYS:
            f.attrs[k] = p[k]
        f.attrs["simulator"] = "refm.sim.lattice (port of spatial_prediction Simulation)"
        for split, items in (("train", train), ("valid", valid)):
            grp = f.create_group(f"{stem}_{split}")
            width = len(str(len(items)))
            for j, d in enumerate(items):
                g = grp.create_group(f"{sequence_name}_0_{str(j).zfill(width)}")
                g.create_dataset("colony", data=d["colony"], compression="lzf")
                for key in ("treatment_plan", "sizes", "resistant_number", "sensitive_number", "save_steps"):
                    g.create_dataset(key, data=np.asarray(d[key]).astype(np.int32), compression="lzf")
                g.attrs["creation datetime"] = str(datetime.datetime.now()).encode("utf-8")
                g.attrs["colony_radius"] = d["colony_radius"]
                g.attrs["colony_mixing_ratio"] = d["mixing_ratio"]
                g.attrs["proliferation_rate_sensitive"] = d["proliferation_rate_sensitive"]
                g.attrs["proliferation_rate_resistant"] = d["proliferation_rate_resistant"]
                g.attrs["proliferation_difference"] = d["proliferation_rate_sensitive"] / d["proliferation_rate_resistant"] - 1.0
                g.attrs["random_seed"] = d["random_seeds"][0]


__all__ = [
    "DEFAULT_PARAMS", "LatticeColony", "LatticeResult", "create_ascending_list", "downscale", "encode",
    "load_config", "seed_for_run", "simulate", "treatment_strategy", "write_spatial_prediction",
]
