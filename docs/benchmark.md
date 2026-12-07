# Benchmark

A fixed, reproducible test that every method has to pass in the same way, on CPU or GPU.

## What is tested

A **suite** is a list of test colonies defined in `src/refm/bench/suites.py`. Each colony
(a *case*) has:

- **its own seed**, from a range that no training dataset uses (7,000,000 and up; datasets use
  202,600,000 and up), so test colonies are never seen in training;
- **a fitness difference s = p_S/p_R − 1.** Two thirds of the cases are near-neutral
  (0.005 ≤ |s| < 0.05) and one third moderate (0.05 ≤ |s| ≤ 0.15), in both directions:
  negative s means resistance is an advantage, positive s means it has a cost;
- **one treatment onset** that then stays on until the end, or no treatment;
- **a start step.** The colony grows untreated up to it.

From the exact lattice state at the start step, the simulator is restarted many times with
independent random numbers. The ensemble of restarts is the **ground truth**. A method sees
the colony's past rings (every 2 steps up to the start) and the treatment plan, and
predicts an ensemble of futures at the suite's output times.

| Suite | Cases | Restarts | Output times | Compared at | Where |
|---|---:|---:|---|---:|---|
| `cpu_small` | 12 | 32 | every 8 steps, 30 → 158 | 128 bins | cloud / laptop |
| `full` | 48 | 64 | every 4 steps, 30 → 158 | 512 bins | GPU machine |

`cpu_small` has 8 near-neutral and 4 moderate cases. Half favour resistance and half make
it costly. Treatment starts at step 46, 78 or 110, or never.

The simulation is exact integer arithmetic, so a suite built on any machine gives the same
`suite_checksum` in `manifest.json`. Compare that number to check that two machines test
the same thing.

## Metrics

All methods are averaged to the suite's resolution and compared on the same output times.
Lower is better.

| Headline metric | Meaning |
|---|---|
| Final resistant fraction (W1) | Wasserstein-1 distance between the distributions of the mean resistant fraction at the last time |
| Takeover time (W1, steps) | Treated cases: distance between distributions of the time from onset until 90 % of the front is resistant. Members that never get there count as reaching it at the horizon |
| Sector survival (Brier) | For every resistant sector at the start: squared difference between the simulator's and the method's probability that it still reaches the front at the end |
| Radius drift (cells) | Difference of the mean front radius at the last time |

**Noise floor.** Each metric is also computed between the two halves of the simulator
ensemble. No method can meaningfully beat that score; it is printed as the first row of
every table.

**Diagnostics** (in `result.json`):
- W1 distances over time for resistant fraction, sector count, radius, roughness and bulge;
- 80 % interval coverage and rank histogram of the final fraction;
- the share of fractional bins;
- sectors appearing from nothing: `spurious_sectors`, the number per frame of sectors with no
  ancestor at the start;
- sector births (`sector_births`, also in the report): resistant sectors that appear with no
  resistant bin on or next to them in the previous frame, per 100 steps and colony. Mutation
  is switched off in these simulations, so in the simulator these are thin sectors crossing
  the 50 % threshold. Its rate is in `reference.json` and in the report's first row, and a
  method's rate is shown as a multiple of it;
- prediction time per case.

## Methods

| Spec | Method |
|---|---|
| `persistence` | Start ring unchanged, front advancing at its recent speed (a floor any model must beat) |
| `walk:<dataset>` | Boundary random walk (`refm.baselines`), α and D fitted on the dataset's training colonies |
| `ar:<model dir>[:dt]` | Step-by-step ring flow model (`refm.ml.flow`), rolled out in steps of dt |
| `kymo:<model dir>` | Whole-trajectory flow model (`refm.ml.kymo`): the whole future kymograph in one sample |

A new method needs only a class with `label`, `n_bins` and
`predict(case_input, members, seed)` (see `src/refm/bench/methods.py`). Its `n_bins` must be a
multiple of the suite's evaluation resolution, because the predictions are pooled down to it.
The two baselines run at 256 bins, or at the evaluation resolution if that is larger (512 on
`full`).

## Running it

1. Build the ground truth. This runs on CPU; on 4 cores `cpu_small` takes about 20 minutes.

   ```
   python scripts/bench_build.py --suite cpu_small --workers 4
   ```

2. Run methods:

   ```
   python scripts/bench_run.py --suite cpu_small --method persistence --method walk:data/lattice_v2 --method ar:runs/ar_v2 --method kymo:runs/kymo_v2
   ```

3. Compare them:

   ```
   python scripts/bench_report.py --suite cpu_small
   ```

Results go to `results/bench/<suite>/<method>/result.json`. The comparison is written to
`results/bench/<suite>/report.md` and `summary.json`. Add `--device cuda` to `bench_run.py`
on a GPU machine, and use `--suite full` there.

4. To test whether a variant of a model is better than the model it changes, compare the two case
   by case. The first command scores the baseline again with another sampling seed:

   ```
   python scripts/bench_run.py --suite cpu_small --seed 1 --out results/bench_seed1 --method kymo:runs/kymo6k_base
   python scripts/bench_compare.py --suite cpu_small --baseline kymo:kymo6k_base --method kymo:kymo6k_time --repeat results/bench_seed1
   ```

   For every case group and headline metric, this prints:
   - the mean difference from the baseline;
   - a 90 % bootstrap interval over cases;
   - how many cases got better or worse.

   Sector births count as the distance to the simulator's rate. The re-scored baseline shows how
   far a score moves from sampling alone, so a difference of that size is noise. Differences
   between training seeds would need a second trained model.

## Known limitation: the ground truth conditions on the exact lattice

The simulator restarts all begin from the same *lattice* state: every cell in place. Methods only
see the *ring*: resistant fraction and radius per bin, every 2 steps. On `cpu_small` the restarts
barely differ. The two halves of an ensemble differ by 0.004 in the final resistant fraction (W1)
and by 0.3 steps in takeover time. Once the lattice state at step 30 is fixed, the future is
almost determined.

A ring-based model cannot know the lattice, so its ensemble is expected to be wider than this
ground truth, and its coverage scores are pessimistic. The headline metrics therefore mainly
measure whether the mean outcome is right.

A truth that conditions on the ring only would need many different lattices that share the same
ring history. One option is to restart from earlier steps of many colonies with the same
parameters and keep those whose rings at the start step match. That is a possible extension,
not implemented yet.
