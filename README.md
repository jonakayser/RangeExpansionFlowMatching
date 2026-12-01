# RangeExpansionFlowMatching

Flow-matching models for the stochastic front dynamics of growing two-population
biofilms (drug-sensitive majority, resistant minority), before and after treatment.
See [`vision.md`](vision.md) for the scientific goals and roadmap.

**Status:** Phases 0 and 1 are done: project setup, a shared ring data format, the
ring extractor, and a minimal Eden simulator with a treatment switch. No ML code yet.

## Install

```bash
pip install -e ".[dev]"
python -m pytest
```

## Layout

```
src/refm/
  labels.py        label codes: 0 empty, 1 sensitive, 2 resistant
  data/format.py   RingTrajectory + HDF5 save/load (shared by sims and real data)
  rings/extract.py label image -> ring (front radius, resistant fraction, fold-over)
  sim/eden.py      minimal two-population Eden model (numba)
  sim/pipeline.py  simulate -> extract -> RingTrajectory, parallel dataset generation
scripts/
  generate_eden_rings.py   build an HDF5 ring dataset
  plot_eden_example.py     visual check of one treated colony
tests/
```

## Quick start

```bash
python scripts/plot_eden_example.py --out outputs/eden_example.png
```

```bash
python scripts/generate_eden_rings.py --out data/eden_small.h5 --n-traj 16 --r-max 300 --t-end 200 --dt-frame 4 --p-resistant 0.05 0.15 --cost 0 0.05 --t-treatment 80 140 --workers 4
```

```python
from refm.data import load_rings
trajs, attrs = load_rings("data/eden_small.h5")
trajs[0].ring                  # (T, 2, N): channel 0 resistant fraction, 1 radius
trajs[0].time_since_treatment  # (T,), NaN before treatment
trajs[0].fold_fraction         # (T,), share of bins where r(theta) is not single-valued
```

## Conventions

- **Lengths** are in cell widths. The extractor converts with `cell_width_px`.
- **Angles:** bin `k` covers `[2πk/N, 2π(k+1)/N)`, measured from the image +x
  (column) axis towards +y (row). Displayed with rows pointing down, that is clockwise.
- **Number of bins:** `n_bins_for_radius(r_max)` gives about one cell per bin at the
  largest radius, rounded up to a multiple of 64.
- **Colony centre:** estimated once, from the first frame, and kept fixed for the whole
  movie (`estimate_center`). Re-centring every frame would add fake radius changes.
- **Resistant fraction:** the share of resistant area among occupied area, within
  `band_depth` cell widths (default 3) behind the front. It is averaged over several
  rays per bin, so a sector narrower than a bin still shows up as a fraction.
- **Fold-over:** `n_crossings > 1` means a ray hits the front more than once. Empty
  gaps shorter than `min_gap` (default 2 cell widths) count as roughness, not folds.
  The front radius is always the *outermost* occupied point.
- **Treatment:** stored as a per-frame on/off flag. Simulations also store the exact
  switch-on time in `meta["t_treatment"]`.

## Plugging in other simulators and real data

All data, from any source, ends up as `RingTrajectory` objects saved with `save_rings`.

- **Simulators that write images:** convert each frame to a label image (0/1/2), then
  call `refm.rings.extract_movie(frames, times, treatment_on, n_bins, ...)`. This is
  the preferred route, because simulated and real data then go through the same
  extraction code.
- **Real movies:** turn the two segmentation channels into a label image with
  `labels_from_masks(sensitive_mask, resistant_mask)`, then call `extract_movie` with
  `cell_width_px` set to the pixels per cell width.
- **Simulators that already output rings** can build `RingTrajectory` directly.

## Eden model (placeholder)

A square lattice where each front cell divides into a random empty neighbour, with
type-specific rates and Gillespie timing. A filled disk of radius `r0` starts
well-mixed with resistant probability `p_resistant`. From `t_treatment` on, the
sensitive rate drops to `rate_sensitive_treated` (default 0). About 250k cells take
under 0.1 s.

Known limitations, which are reasons to replace it with the project's simulators:

- Sector boundaries wander strongly, so very few sectors survive. Out of about 10%
  resistant cells at the start, typically 0 to 2 sectors remain at radius 250.
- The square lattice gives a weak 4-fold shape bias in `r(θ)` (about 1% of the radius
  at R ≈ 300).
- Only the outermost layer of cells grows. There is no finite growth zone behind the
  front and no mechanics.
