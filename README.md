# RangeExpansionFlowMatching

Flow-matching models for the stochastic front dynamics of growing two-population
biofilms (drug-sensitive majority, resistant minority), before and after treatment.
See [`vision.md`](vision.md) for the scientific goals and roadmap.

**Status:** the full loop runs, as a CPU prototype and at full resolution on a GPU:
- **Simulator:** the lab's lattice simulation from
  [KayserLab/spatial_prediction](https://github.com/KayserLab/spatial_prediction), ported
  into `refm.sim.lattice`. It is identical draw for draw to the original.
- **Data:** ring datasets from that simulator, plus readers for its own HDF5 files (simulated
  or yeast).
- **Phase 2:** statistics and a boundary random-walk baseline.
- **Phase 3:** a conditional flow-matching model.
- **Phase 4:** calibration against repeated simulations from the same state.
- **Benchmark:** fixed suites of fresh test colonies with simulator ensembles as ground truth,
  one interface for every method, and headline metrics against a noise floor
  ([`docs/benchmark.md`](docs/benchmark.md)).
- **Whole-trajectory model:** a flow model that generates a colony's entire future kymograph in
  one sample (`refm.ml.kymo`). Trained on the GPU, it and a step-by-step model with a longer
  history are the two best methods on the benchmark so far (see "Benchmark results (GPU)").

The CPU settings below use 256 bins and a small network. The GPU run trains at the full 2,048
bins (see "GPU results" below).

## Install

```bash
pip install -e ".[dev]"
python -m pytest
```

The model code needs PyTorch (`pip install torch`). The lattice simulator needs Pillow, SciPy
and PyYAML, which are installed with the package.

A GPU makes training at full resolution practical. See [`docs/gpu_windows.md`](docs/gpu_windows.md)
for running on a Windows machine with an NVIDIA GPU: set-up, the suggested next dataset, the
training command and calibration.

## Main workflow

1. **Generate data.** Simulate 160 colonies with the lab simulation's parameter ranges.
   Each colony gets rings from the full-resolution grid every 2 steps, plus
   spatial_prediction-format frames. It takes about 12 s per colony on 4 cores. The run is
   resumable.

   ```bash
   python scripts/generate_lattice_dataset.py --out data/lattice_v1 --n 160 --workers 3
   ```

2. **Train.** CPU-sized settings:

   ```bash
   python scripts/train_flow.py --data data/lattice_v1 --out runs/flow_v1 --n-bins 256 --width 32 --mults 1 2 4 4 --steps 4000 --cond-noise 0.02
   ```

3. **Calibrate.** Compare the model and the baseline against repeated simulations from
   the same state:

   ```bash
   python scripts/calibrate.py --data data/lattice_v1 --model runs/flow_v1 --colonies 6 --members 32
   ```

4. **Export** a JSON file for the review page:

   ```bash
   python scripts/export_review.py --data data/lattice_v1 --model runs/flow_v1 --out review.json
   ```

   For a 2,048-bin model, add `--n-bins 512 --members 1`. This keeps the file at about 10 MB.

## Layout

```
src/refm/
  labels.py        label codes: 0 empty, 1 sensitive, 2 resistant
  data/format.py   RingTrajectory + HDF5 save/load (shared by sims and real data)
  rings/extract.py label image -> ring (front radius, resistant fraction, fold-over)
  sim/eden.py      minimal two-population Eden model (numba)
  data/spatial_prediction.py  reader for the spatial_prediction HDF5 format
  sim/pipeline.py  simulate -> extract -> RingTrajectory, parallel dataset generation
  sim/lattice.py   port of the lab lattice simulation (main simulator), restarts, export
  stats.py         sectors, lineages, roughness, takeover time, ensemble metrics
  baselines.py     boundary random-walk baseline (fitted alpha, D)
  ml/data.py       training pairs and encoding (state, growth, treatment conditioning)
  ml/model.py      circular 1D U-Net with FiLM conditioning
  ml/flow.py       flow-matching training, Euler sampler, ensemble rollouts (optional history)
  ml/kymo.py       whole-trajectory (kymograph) flow model: 2D U-Net over time x angle,
                   optional attention along time and across angle
  bench/           benchmark suites, ground-truth builder, methods, metrics, runner,
                   paired comparison of a variant with its baseline
  viz.py           overview figure for one trajectory
scripts/
  generate_eden_rings.py          build an HDF5 ring dataset from the minimal Eden model
  plot_eden_example.py            visual check of one treated Eden colony
  convert_spatial_prediction.py   spatial_prediction HDF5 (sim or yeast) -> ring dataset
  run_spatial_prediction.py       run the lab simulation, rings from its full-resolution grid
  plot_spatial_prediction.py      visual check of one spatial_prediction colony
  generate_lattice_dataset.py     dataset from the lattice simulation (rings + lab format)
  train_flow.py                   train the flow model
  calibrate.py                    model and baseline vs repeated simulations
  export_review.py                results JSON for the review page
  train_kymo.py                   train the whole-trajectory model
  bench_build.py                  build a benchmark suite (simulator restarts)
  bench_run.py, bench_report.py   run methods on a suite, compare them
  bench_compare.py                compare a variant with a baseline case by case
  export_bench_review.py          benchmark JSON for the review page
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

## Data from spatial_prediction

The lab project [KayserLab/spatial_prediction](https://github.com/KayserLab/spatial_prediction)
stores three kinds of data in one HDF5 layout: its lattice simulation
(`src/simulation/Simulation.py`, parameters in `config/simulation.yaml`), the
`streaksim` boundary random-walk export, and real yeast movies
(`TransformYeastData.py`). Each colony holds one-hot 256-px frames at irregular save
steps plus the treatment flag of every simulation step.

```bash
python scripts/convert_spatial_prediction.py --in colony.hdf5 --out data/colony_rings.h5
```

- **Units:** the simulation runs on a grid 16 times finer than the stored images, so
  one pixel is 16 cells (`--cells-per-px`). Set it from the microscope calibration for
  yeast data. Band depth and fold gap are given in pixels (3 and 2).
- **Treatment:** `treatment_on[k] = treatment_plan[save_steps[k]]`, the treatment applied
  from frame `k` on. The full per-step plan is in `meta["treatment_plan"]`.
- **Radius offset:** the frames lose about 2 px of rim to the erosion that follows
  down-scaling, so radii are about 40 cells smaller than on the full grid.

To keep sectors narrower than one image pixel, run the simulation through
`scripts/run_spatial_prediction.py`. It uses the simulation code unchanged from a
checkout (`--repo`, or `SPATIAL_PREDICTION_ROOT`) and reads the full-resolution lattice
at every save step:

```bash
python scripts/run_spatial_prediction.py --repo ../spatial_prediction --n 8 --workers 4 --treatment full --delay 75 --set neutral_growth=true --out-rings data/sp_fullres_rings.h5 --out-hdf5 data/sp_frames.hdf5
```

One full-size colony (161 steps on 4096²) takes about 50 s on one core. The script
needs no torch: if it is missing, it installs a stand-in for the torch imports in
`src/Helper.py`, which the simulation never calls. It also casts int64 images for
Pillow >= 11. The checkout itself is not modified.

## First results (CPU prototype, `runs/flow_v1`)

- **Data:** 160 colonies with the parameter ranges of `config/simulation.yaml`. 89 % of them
  end with a front that is fully resistant or fully sensitive, decided mainly by
  p_S/p_R − 1 (range −0.3 to +0.3). Only 18 are near-neutral.
- **Training:** 4,000 steps, 16 min on 4 CPU threads. Validation loss 0.019.
- **Treated calibration:** 3 colonies, 32 simulator restarts each, full treatment from step 80.
  - Model and baseline both predict the final takeover.
  - The model reproduces front roughness much better (W1 1–7 vs 10–20 cells).
  - The model merges sectors too fast, so takeover comes early (Δt 4: 10.8 vs 14.4 and
    14.8 vs 19.3 steps).
- **Untreated calibration:** 6 colonies, 32 restarts each, from step 30.
  - Accurate for clearly resistant-favoured colonies (p_S/p_R − 1 ≤ −0.13).
  - Overshoots resistant expansion in near-neutral ones: 0.91–1.00 vs 0.67–0.88 at step 160.
    The baseline matches the fraction there.
  - Per-sector survival is similar for model and baseline.
- **Rollout settings:**
  - Δt = 4 steps works best.
  - Projecting rings onto sector structure biases sectors to widen, so it is off by default.

## GPU results (`runs/flow_v2`)

- **Data:** `data/lattice_v2`, 480 colonies with p_S/p_R between 0.85 and 1.15, so 36 % of them are
  near-neutral (|p_S/p_R − 1| < 0.05) against 11 % in v1. 30 minutes with 20 workers on a 24-core
  i9-13900.
- **Training:** 2,048 bins, 10.6M parameters, 20,000 steps of 64 pairs, 27 min on an RTX 4090.
  - Best validation loss 0.0185 at step 12,000; that checkpoint is the saved model.
  - A 40,000-step run reached its minimum at step 20,000 and then overfitted.
- **Treated calibration:** 12 colonies, 64 simulator restarts each, full treatment from step 80.
  - The final resistant fraction is within 0.05 of the simulator in all 12 colonies, and closer to
    it than the baseline in all 12.
  - Takeover (90 % resistant) comes 1 % early to 12 % late, instead of 23 % early.
  - Sectors no longer merge too fast: after 40 steps the model has 1.07 times the simulator's
    sector count, against 0.70 in v1.
- **Untreated calibration:** 12 colonies, 64 restarts each, from step 30.
  - Within 0.05 of the simulator in 8 of 12 colonies (v1: 2 of 6).
  - The other 4 are near-neutral (p_S/p_R − 1 from −0.055 to −0.015) and end too sensitive:
    0.23 vs 0.62, 0.45 vs 0.60, 0.23 vs 0.46 and 0.01 vs 0.18 at step 160. The CPU model overshot
    towards resistant instead.
  - The mean radius is 45–90 cells too large after 130 steps in all 12 colonies. The baseline is
    within 8 cells.
- **Front roughness:** the model is closer to the simulator than the baseline in 23 of 24 colonies.

**Next:**
- Compare the model's one-interval growth with the simulator's, per bin and by cell type, to find
  where the untreated drift starts.
- Generate more colonies (about 1,000) rather than training longer.
- Give the model a longer history or an estimated fitness.
- Re-run the rollout ablation (`scripts/ablate_rollout.py`) with the GPU model.
- Add streaksim and the yeast movies.

## Attention in the whole-trajectory model (GPU, `full`)

Temporal + angle attention (`--t-attn --a-attn-levels 2`) trained at GPU size, with two training
seeds. The plain model also got a second seed. All four were scored on the 48 cases of `full`.
The tables, the failure cases and the commands are in
[`docs/benchmark_results.md`](docs/benchmark_results.md). The simulator makes 0.145 sector births
per 100 steps.

| Model | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Sector births / 100 steps | s / case |
|---|---:|---:|---:|---:|---:|---:|
| Plain, seed 0 (PR #4) | **0.028** | **0.86** | **0.011** | **12** | 0.19 (1.3×) | 2.7 |
| Plain, seed 1 | 0.035 | 1.00 | 0.012 | 14 | 0.33 (2.3×) | 2.7 |
| Attention, seed 0 | 0.062 | 0.94 | 0.014 | 28 | 0.46 (3.1×) | 4.3 |
| Attention, seed 1 | 0.044 | 0.88 | 0.015 | 20 | 0.25 (1.7×) | 4.3 |

- **Attention does not help.** In all four pairings with a plain model, case by case, the final
  fraction and the radius drift are worse, with the 90 % intervals above zero. Survival is a
  little worse, takeover unchanged, and sampling takes 1.6 times as long.
- **The harm is in early-treated colonies where resistance is costly.** Both attention models
  predict too much resistance there. Attention seed 0 also invents resistant sectors, up to 55 %
  of the front, in three colonies that have no resistance left; the simulator stays at 0 %.
- **Two training seeds differ much more than two sampling seeds.** Plain seed 1 is worse than
  plain seed 0 on the final fraction (+0.008, interval +0.002 to +0.014), against +0.001 for
  sampling the same model again. Any variant needs at least two seeds.
- **The validation loss is the same for all four** (0.0127–0.0128).

## Attention in the whole-trajectory model (CPU, `cpu_small`)

Branch `claude/kymo-attention-179663100410013`, not merged. `refm.ml.kymo` gets three attention
options and a cheap control, all off by default: `--t-attn`, `--t-attn-window`,
`--a-attn-levels` and `--hist-film`. Each was compared with the same model without it, all
trained for 6,000 steps on CPU at 128 bins and scored on the 12 cases of `cpu_small`. The tables,
the decision rule and the caveats are in [`docs/benchmark_results.md`](docs/benchmark_results.md).
Lower is better. The simulator makes 0.37 sector births per 100 steps.

| Model | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Sector births / 100 steps | s / case |
|---|---:|---:|---:|---:|---:|
| No attention (baseline) | 0.017 | 1.0 | 0.023 | 0.22 | 6.8 |
| Pooled history (control) | 0.015 | 1.0 | 0.020 | 0.24 | 6.7 |
| Temporal attention | 0.017 | 1.0 | 0.022 | 0.22 | 8.7 |
| Temporal attention, ±2 bins | 0.016 | 1.0 | 0.021 | 0.24 | 11.9 |
| Temporal + angle attention | 0.018 | 1.0 | 0.021 | 0.24 | 9.1 |
| PR #3 model (3,000 steps) | 0.040 | 1.7 | 0.030 | 0.26 | 6.5 |

- **No variant passes the decision rule.** None improves sector births or survival by more than
  the benchmark's sampling noise, so nothing goes to the GPU. Temporal + angle attention comes
  closest: its birth rate moves 0.026 per 100 steps closer to the simulator's, but not
  significantly.
- **The cheap control does at least as well as attention**, at no extra sampling cost.
- **Training twice as long did more than any option.** The final fraction improved from 0.040 to
  0.017.
- **128 bins cannot show the GPU problem.** Here the models make too few new sectors (0.6 times
  the simulator's rate), while the 512-bin GPU model makes too many (1.3 times by the birth
  metric; the 2.5 times quoted before counted sectors without an ancestor at the start).

**Next:**
- Find out where the 512-bin model's extra sector births come from, for example thin sectors
  flickering around the 50 % threshold. Attention does not fix them (previous section).
- The pooled-history control is the one option from this round not yet tried on the GPU.

## Benchmark results (GPU, `full`)

48 fresh test colonies with 64 simulator restarts each, frames every 4 steps, compared at 512
bins. Everything was trained on `lattice_v2` on an RTX 4090. Full tables, the `cpu_small`
cross-check and the findings are in [`docs/benchmark_results.md`](docs/benchmark_results.md).
Lower is better. The noise floor is 0.004 on the final fraction and 0.2 steps on takeover.

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0.326 | 25.2 | 0.362 | 242 | 0.06 | 0.0 |
| Boundary walk | 0.049 | 6.4 | 0.038 | 41 | 0.53 | 0.1 |
| Step-by-step flow (PR #2, `flow_v2`) | 0.040 | 1.7 | 0.018 | 36 | 0.67 | 11.3 |
| Step-by-step + 6 intervals of history | **0.023** | **0.6** | **0.011** | 14 | 0.78 | 11.4 |
| Whole trajectory (kymograph, 512 bins) | 0.028 | 0.9 | **0.011** | **12** | 0.80 | 2.7 |

- **The whole-trajectory model's CPU weaknesses are gone.** Its fronts are as sharp as the
  simulator's (1.5 % fractional bins against 1.4 %; 9 % on CPU), and its ensembles are no longer
  too narrow (coverage 0.80; 0.16 on CPU). On `cpu_small` it has the best final fraction of any
  method (0.018).
- **It is still weak on untreated colonies.** Its final fraction there is 0.043, against 0.020 for
  the history model and 0.028 for the walk. The history model is also closer on most single
  colonies: on final fraction in 28 of 48, the whole-trajectory model in 15.
- **History still helps at 2,048 bins.** Six intervals of history instead of the last 2 steps
  bring the final fraction from 0.040 to 0.023 and the radius drift from 36 to 14 cells. The
  untreated radius drift from the PR #2 calibration (62 cells here) falls to 7.
- **The walk is beaten on average, not everywhere.** Every flow model beats it on all four mean
  scores, but per colony it is still closer than the whole-trajectory model in 22 of 48. It
  remains best on the radius of untreated colonies, and on sector survival at `cpu_small`'s
  128 bins.

**Next:**
- Find out why the whole-trajectory model misses untreated colonies and creates spurious
  sectors (2.5 times the simulator's rate).
- Decide how to handle the nearly deterministic ground truth (see `docs/benchmark.md`). Until
  then, coverage says little on moderate colonies.
- Generate more colonies (about 1,000). Both models' validation losses levelled off by step 18,000
  without overfitting, so more data is the likelier gain than longer training.

## Benchmark results (CPU, `cpu_small`)

12 fresh test colonies, 32 simulator restarts each. Full tables and findings are in
[`docs/benchmark_results.md`](docs/benchmark_results.md). Lower is better; the noise floor is
0.004 on the final fraction and 0.3 steps on takeover.

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | s / case |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.305 | 30.3 | 0.259 | 195 | 0.0 |
| Boundary walk | 0.026 | 5.1 | **0.006** | 27 | 0.1 |
| Step-by-step flow (lattice_v2) | 0.034 | 2.4 | 0.020 | 37 | 57 |
| Step-by-step + history | **0.024** | 2.1 | 0.022 | **16** | 33 |
| Whole trajectory (kymograph) | 0.040 | **1.7** | 0.030 | 25 | **4.4** |

- **History helps most:** longer history is the biggest gain for the step-by-step model.
- **The whole-trajectory model** has the best takeover timing and is 8–13× faster, but it is still
  blurry and undertrained on CPU.
- **The baseline still wins on sectors:** the boundary walk predicts per-sector survival best.

**Next (GPU):**
- Build the `full` suite.
- Train the whole-trajectory model at 512 bins × 32 frames, and the history variant at 2,048 bins.
- Run all methods (`docs/gpu_windows.md`, section 5).

## Lattice simulation (main simulator)

`refm.sim.lattice` ports `src/simulation/Simulation.py` and its numba growth kernel from
spatial_prediction (commit 00274aa). For the same seed it reproduces the original's frames,
counts, treatment plans, final lattice and random-generator state.
`tests/test_lattice_equivalence.py` checks 7 configurations against a checkout. It adds:

- `LatticeColony.restart(seed)`, for independent replicates from the same state
  (calibration),
- rings from the 4096² lattice at any step,
- `write_spatial_prediction()`, so the generated data also works with the lab's training
  code.

The nutrient field is not ported. It is switched off in the original.

**Model conditioning.** The model sees:
- the current ring: resistant fraction, plus front shape relative to the mean radius,
- the growth per step over the previous interval, which carries the hidden sensitive and
  resistant growth rates,
- Δt,
- the share of treated steps in the interval,
- the treatment state, and the time since treatment onset,
- the mean radius.

It predicts the next resistant fraction and the growth per step. Fitness is not given
directly, so the same model can run on real data.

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
