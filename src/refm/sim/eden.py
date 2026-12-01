"""Minimal two-population Eden model with a treatment switch.

This is a *placeholder* simulator: cheap, stochastic, and producing the right
qualitative features (sector formation and coarsening at a rough front, bulging
resistant sectors after treatment). It is meant to be replaced or complemented
by the project's existing simulators, which only need to produce label images
(or rings) in the same format.

Model
-----
Square lattice, sites EMPTY / SENSITIVE / RESISTANT (:mod:`refm.labels`).
A cell is *active* if at least one of its neighbours is empty. Each active cell
divides at rate ``rate[type]`` into a uniformly chosen empty neighbour, and the
daughter inherits its type (no switching). Time advances by the Gillespie rule,
so one time unit is roughly one division of an active front cell.

* Initial condition: a filled disk of radius ``r0`` centred on the lattice,
  each cell resistant independently with probability ``p_resistant``.
* Treatment: from ``t_treatment`` on, the rates become
  ``rate_sensitive_treated`` / ``rate_resistant_treated``.
* The run stops when a cell reaches distance ``r_max`` from the centre (the
  lattice is sized for that).

Randomness comes from a ``numpy.random.Generator`` feeding uniform numbers to
the compiled kernel, so runs are reproducible for a given seed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numba as nb
import numpy as np

from ..labels import EMPTY, RESISTANT, SENSITIVE

MARGIN = 4  # empty border (sites) kept around the colony

_STATUS_REACHED_TIME = 0
_STATUS_NEED_RANDOM = 1
_STATUS_REACHED_RMAX = 2
_STATUS_FROZEN = 3


@dataclass(frozen=True)
class EdenParams:
    """Parameters of the two-population Eden model (lengths in cell widths)."""

    r0: float = 20.0
    p_resistant: float = 0.05
    rate_sensitive: float = 1.0
    rate_resistant: float = 0.95  # < rate_sensitive: fitness cost of resistance
    t_treatment: float | None = None  # None: never treated
    rate_sensitive_treated: float = 0.0
    rate_resistant_treated: float | None = None  # None: unchanged by treatment
    r_max: float = 300.0
    neighborhood: int = 4  # 4 (von Neumann) or 8 (Moore)

    def __post_init__(self) -> None:
        if self.neighborhood not in (4, 8):
            raise ValueError("neighborhood must be 4 or 8")
        if not 0 <= self.p_resistant <= 1:
            raise ValueError("p_resistant must be in [0, 1]")
        if self.r0 <= 0 or self.r_max <= self.r0:
            raise ValueError("need 0 < r0 < r_max")
        rates = [self.rate_sensitive, self.rate_resistant, self.rate_sensitive_treated]
        if self.rate_resistant_treated is not None:
            rates.append(self.rate_resistant_treated)
        if min(rates) < 0:
            raise ValueError("rates must be non-negative")

    def rates(self, treated: bool) -> np.ndarray:
        """Division rates indexed by label (index 0 = empty, unused)."""
        if not treated:
            return np.array([0.0, self.rate_sensitive, self.rate_resistant])
        r_res = self.rate_resistant if self.rate_resistant_treated is None else self.rate_resistant_treated
        return np.array([0.0, self.rate_sensitive_treated, r_res])

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- numba kernel
@nb.njit(cache=True, inline="always")
def _has_empty(lattice, i, offsets):
    for o in offsets:
        if lattice[i + o] == 0:
            return True
    return False


@nb.njit(cache=True, inline="always")
def _add_active(i, kind, active, n_active, pos):
    pos[i] = n_active[kind]
    active[kind, n_active[kind]] = i
    n_active[kind] += 1


@nb.njit(cache=True, inline="always")
def _remove_active(i, kind, active, n_active, pos):
    p = pos[i]
    last = active[kind, n_active[kind] - 1]
    active[kind, p] = last
    pos[last] = p
    n_active[kind] -= 1
    pos[i] = -1


@nb.njit(cache=True)
def _build_active(lattice, offsets, active, n_active, pos):
    n_active[:] = 0
    pos[:] = -1
    for i in range(lattice.shape[0]):
        lab = lattice[i]
        if lab != 0 and _has_empty(lattice, i, offsets):
            _add_active(i, lab - 1, active, n_active, pos)


@nb.njit(cache=True)
def _advance(lattice, side, offsets, active, n_active, pos, rates, t, t_stop,
             uniforms, u_idx, cy, cx, r2_max, r2_far):
    """Run events until t_stop, r_max, random-buffer exhaustion or freezing."""
    empties = np.empty(offsets.shape[0], dtype=np.int64)
    n_u = uniforms.shape[0]
    while True:
        w_s = rates[1] * n_active[0]
        w_r = rates[2] * n_active[1]
        w = w_s + w_r
        if w <= 0.0:
            return t, u_idx, _STATUS_FROZEN, r2_far
        if u_idx + 4 > n_u:
            return t, u_idx, _STATUS_NEED_RANDOM, r2_far
        dt = -math.log(1.0 - uniforms[u_idx]) / w
        if t + dt >= t_stop:
            # exponential waiting times are memoryless: drop this event
            return t_stop, u_idx + 1, _STATUS_REACHED_TIME, r2_far
        t += dt
        kind = 0 if uniforms[u_idx + 1] * w < w_s else 1
        n = n_active[kind]
        p = min(int(uniforms[u_idx + 2] * n), n - 1)
        mother = active[kind, p]
        n_empty = 0
        for o in offsets:
            if lattice[mother + o] == 0:
                empties[n_empty] = mother + o
                n_empty += 1
        daughter = empties[min(int(uniforms[u_idx + 3] * n_empty), n_empty - 1)]
        u_idx += 4

        lattice[daughter] = kind + 1
        if _has_empty(lattice, daughter, offsets):
            _add_active(daughter, kind, active, n_active, pos)
        for o in offsets:
            nb_i = daughter + o
            if pos[nb_i] >= 0 and not _has_empty(lattice, nb_i, offsets):
                _remove_active(nb_i, lattice[nb_i] - 1, active, n_active, pos)

        dy = daughter // side - cy
        dx = daughter % side - cx
        r2 = dy * dy + dx * dx
        if r2 > r2_far:
            r2_far = r2
            if r2 >= r2_max:
                return t, u_idx, _STATUS_REACHED_RMAX, r2_far


# ------------------------------------------------------------------ simulation
class EdenSimulation:
    """Stateful Eden run; advance with :meth:`run_until` and read :attr:`labels`."""

    def __init__(self, params: EdenParams, seed: int | np.random.SeedSequence | None = None,
                 random_buffer: int = 1 << 20):
        self.params = params
        self.rng = np.random.default_rng(seed)
        self.side = 2 * (math.ceil(params.r_max) + MARGIN) + 1
        c = self.side // 2
        self.center = np.array([c, c], dtype=np.float64)

        yy, xx = np.mgrid[: self.side, : self.side]
        disk = (yy - c) ** 2 + (xx - c) ** 2 <= params.r0**2
        lattice = np.zeros((self.side, self.side), dtype=np.int8)
        n0 = int(disk.sum())
        lattice[disk] = np.where(self.rng.random(n0) < params.p_resistant, RESISTANT, SENSITIVE)
        self._lattice = lattice.ravel()

        s = self.side
        if params.neighborhood == 4:
            self._offsets = np.array([-s, s, -1, 1], dtype=np.int64)
        else:
            self._offsets = np.array([-s - 1, -s, -s + 1, -1, 1, s - 1, s, s + 1], dtype=np.int64)
        self._active = np.zeros((2, s * s), dtype=np.int64)
        self._n_active = np.zeros(2, dtype=np.int64)
        self._pos = np.full(s * s, -1, dtype=np.int64)
        _build_active(self._lattice, self._offsets, self._active, self._n_active, self._pos)

        self._buffer_size = random_buffer
        self._uniforms = self.rng.random(random_buffer)
        self._u_idx = 0
        self.t = 0.0
        self._r2_far = float(params.r0**2)
        self.reached_r_max = False
        self.frozen = False  # no cell can divide any more

    # ----------------------------------------------------------- properties
    @property
    def labels(self) -> np.ndarray:
        """Copy of the current lattice as an (L, L) label image."""
        return self._lattice.reshape(self.side, self.side).copy()

    @property
    def treated(self) -> bool:
        tt = self.params.t_treatment
        return tt is not None and self.t >= tt

    @property
    def max_radius(self) -> float:
        return math.sqrt(self._r2_far)

    def counts(self) -> dict[str, int]:
        return {
            "sensitive": int(np.count_nonzero(self._lattice == SENSITIVE)),
            "resistant": int(np.count_nonzero(self._lattice == RESISTANT)),
        }

    # ------------------------------------------------------------- dynamics
    def run_until(self, t_target: float) -> float:
        """Advance to time ``t_target`` (or until r_max is reached). Returns t."""
        cy, cx = int(self.center[0]), int(self.center[1])
        r2_max = self.params.r_max**2
        while self.t < t_target and not self.reached_r_max:
            t_stop = t_target
            tt = self.params.t_treatment
            if tt is not None and self.t < tt < t_target:
                t_stop = tt  # rates change at tt
            rates = self.params.rates(self.treated)
            t, self._u_idx, status, self._r2_far = _advance(
                self._lattice, self.side, self._offsets, self._active, self._n_active,
                self._pos, rates, self.t, t_stop, self._uniforms, self._u_idx,
                cy, cx, r2_max, self._r2_far,
            )
            self.t = float(t)
            if status == _STATUS_NEED_RANDOM:
                self._uniforms = self.rng.random(self._buffer_size)
                self._u_idx = 0
            elif status == _STATUS_REACHED_RMAX:
                self.reached_r_max = True
            elif status == _STATUS_FROZEN:
                self.frozen = True
                self.t = t_stop  # nothing changes until the rates do
            else:
                self.frozen = False
        return self.t
