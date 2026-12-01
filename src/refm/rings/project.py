"""Project a noisy resistant-fraction ring onto sector structure.

Real rings are 0 or 1 almost everywhere: fractional values occur only in the bins
where a sector edge falls, or for sectors narrower than one bin. Generated rings
carry small errors everywhere, and fed back autoregressively these smear sectors
out and create resistant mass from nothing. :func:`project_sectors` restores the
structure after every rollout step:

* bins of a resistant run (f > 0.5) become 1,
* bins next to a run keep their fraction (sub-bin edge position),
* other bins become 0, unless their fraction exceeds ``isolated`` (a sector
  narrower than one bin, kept as is).
"""

from __future__ import annotations

import numpy as np


def project_sectors(fraction: np.ndarray, isolated: float = 0.25, threshold: float = 0.5) -> np.ndarray:
    """Project one ring (N,) or a batch (..., N) of resistant fractions; see module docstring."""
    f = np.clip(np.nan_to_num(np.asarray(fraction, dtype=np.float32), nan=0.0), 0.0, 1.0)
    core = f > threshold
    edge = (np.roll(core, 1, axis=-1) | np.roll(core, -1, axis=-1)) & ~core
    keep_isolated = ~core & ~edge & (f >= isolated)
    out = np.where(core, 1.0, 0.0).astype(np.float32)
    out = np.where(edge | keep_isolated, f, out)
    return out
