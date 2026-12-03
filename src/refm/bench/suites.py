"""Benchmark suites: fixed test colonies whose futures are known as simulator ensembles.

A *case* is one fresh colony (own seed range, never used for training) simulated
without treatment up to ``start``. From that exact lattice state the simulator is
restarted ``members`` times with independent random numbers and a single treatment
onset that then stays on (or no treatment). The ensemble of restarts is the ground
truth every method is compared against.

Fitness: s = p_S / p_R - 1 (the lab's ``proliferation_difference``; negative means the
resistant cells grow faster). Cases come in both directions: two thirds near-neutral
(0.005 <= |s| < 0.05) and one third moderate (0.05 <= |s| <= 0.15).

Suites are defined here in code (versioned), so every machine builds the same cases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SUITE_VERSION = 1
TEST_SEED_BASE = 7_000_000  # datasets use 2026 * 100000 + i; tests never overlap with them


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    seed: int
    fitness: float  # p_S / p_R - 1
    rate_resistant: float
    mixing_ratio: float  # share of sensitive cells in the inoculum
    colony_radius: float  # inoculum radius in 256-px pixels
    onset: int | None  # treatment from this step on (ring time convention); None = untreated
    start: int
    end: int
    out_dt: int
    stratum: str  # "near-neutral" or "moderate"

    @property
    def rate_sensitive(self) -> float:
        return self.rate_resistant * (1.0 + self.fitness)

    @property
    def out_times(self) -> np.ndarray:
        return np.arange(self.start, self.end + 1, self.out_dt, dtype=float)

    def params(self, num_steps: int = 161) -> dict[str, Any]:
        """Lattice parameters (lab defaults otherwise) for this colony."""
        return {
            "num_steps": num_steps, "save_step_type": "none", "start_step": 0, "step_distance": 10,
            "mixing_ratio_low": self.mixing_ratio, "mixing_ratio_high": self.mixing_ratio,
            "colony_radius_low": self.colony_radius, "colony_radius_high": self.colony_radius,
            "fixed_proliferation_rates": True, "neutral_growth": False,
            "proliferation_rate_sensitive": self.rate_sensitive,
            "proliferation_rate_resistant": self.rate_resistant,
            "treatment_strategy": "None", "treatment_delay": 0,
        }

    def treatment_plan(self, num_steps: int = 161) -> list[int]:
        """Per-step plan: plan[i] = 1 for i >= onset (step i + 1 is then treated)."""
        if self.onset is None:
            return [0] * num_steps
        return [int(i >= self.onset) for i in range(num_steps)]


@dataclass(frozen=True)
class Suite:
    name: str
    cases: tuple[BenchCase, ...]
    members: int  # simulator restarts per case
    eval_bins: int  # all methods are compared at this resolution
    ring_bins: int = 2048  # resolution of the stored ground truth
    fold_depth: float = 64.0
    version: int = SUITE_VERSION
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cases"] = [asdict(c) | {"rate_sensitive": c.rate_sensitive} for c in self.cases]
        return d


def _make_cases(n: int, *, start: int, end: int, out_dt: int, onsets: list[int | None], seed_offset: int) -> list[BenchCase]:
    """n cases: 2/3 near-neutral and 1/3 moderate, alternating fitness sign, onsets cycled."""
    rng = np.random.default_rng(np.random.SeedSequence([SUITE_VERSION, seed_offset]))
    n_moderate = n // 3
    strata = ["near-neutral"] * (n - n_moderate) + ["moderate"] * n_moderate
    cases = []
    counters = {"near-neutral": 0, "moderate": 0}
    for i, stratum in enumerate(strata):
        j = counters[stratum]
        counters[stratum] += 1
        sign = -1.0 if j % 2 == 0 else 1.0  # alternate: resistant favoured / resistant costly
        lo, hi = (0.005, 0.05) if stratum == "near-neutral" else (0.05, 0.15)
        s = sign * float(rng.uniform(lo, hi))
        onset = onsets[(j // 2) % len(onsets)] if stratum == "near-neutral" else onsets[j % len(onsets)]
        cases.append(BenchCase(
            case_id=f"c{i:02d}", seed=TEST_SEED_BASE + seed_offset * 1000 + i, fitness=round(s, 4),
            rate_resistant=round(float(rng.uniform(0.25, 0.35)), 4),
            mixing_ratio=round(float(rng.uniform(0.70, 0.95)), 3), colony_radius=round(float(rng.uniform(35, 45)), 2),
            onset=onset, start=start, end=end, out_dt=out_dt, stratum=stratum,
        ))
    return cases


def get_suite(name: str) -> Suite:
    if name == "cpu_small":
        cases = _make_cases(12, start=30, end=158, out_dt=8, onsets=[None, 46, 78, 110], seed_offset=1)
        return Suite("cpu_small", tuple(cases), members=32, eval_bins=128,
                     notes="12 cases x 32 restarts, frames every 8 steps from step 30 to 158; compared at 128 bins")
    if name == "full":
        cases = _make_cases(48, start=30, end=158, out_dt=4, onsets=[None, 46, 62, 78, 94, 110], seed_offset=2)
        return Suite("full", tuple(cases), members=64, eval_bins=512,
                     notes="48 cases x 64 restarts, frames every 4 steps from step 30 to 158; compared at 512 bins")
    if name == "tiny":  # for tests
        cases = _make_cases(3, start=8, end=24, out_dt=8, onsets=[16, None], seed_offset=3)
        return Suite("tiny", tuple(cases), members=4, eval_bins=32, ring_bins=128, fold_depth=16.0,
                     extra={"picture_size": 48, "upscale_factor": 4, "num_steps": 30, "colony_radius": 6.0})
    raise KeyError(f"unknown suite {name!r} (cpu_small, full, tiny)")


SUITES = ("cpu_small", "full", "tiny")
