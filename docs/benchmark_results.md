# Benchmark results

Three rounds so far, newest first:

- attention in the whole-trajectory model, on CPU on `cpu_small` (branch
  `claude/kymo-attention-179663100410013`, not merged);
- the GPU models on the `full` suite (PR #4);
- the CPU models on `cpu_small` (PR #3).

[`benchmark.md`](benchmark.md) explains the suites and metrics. Lower is better, except for
coverage, where 0.8 is ideal.

## Attention in the whole-trajectory model (CPU, `cpu_small`)

Branch `claude/kymo-attention-179663100410013`, not merged. The question is whether attention
helps the whole-trajectory (kymograph) model. Early events decide late fates, for example whether
a thin resistant sector survives or dies. In the plain U-Net, late frames see early frames only
through coarse, downsampled levels, so a thin early sector may be blurred before it can affect
late frames.

Every option is off by default. With all of them off the model is the PR #3 model, output for
output (`tests/test_kymo.py`). The tests also check each option on its own: rotating the input by
whole bins of the coarsest level rotates the output the same way, as in the plain U-Net.

| Option | Flag | What it adds |
|---|---|---|
| Temporal attention | `--t-attn` | In every U-Net level with at least 4 time rows, each angle bin attends along time. The history frames are extra keys. Positions are step numbers, encoded with rotary embeddings. Pre-norm, residual, conditioned on flow time with adaLN-Zero, so a new block starts as the identity. |
| Angular window | `--t-attn-window 2` | Each bin also attends to the 2 neighbouring bins on each side, over time. |
| Angle attention | `--a-attn-levels 2` | Attention around the ring at the 2 coarsest levels, with circular rotary encoding of whole-number frequencies. It keeps the plain U-Net's rotation symmetry (shifts by whole bins of the coarsest level). |
| Pooled history (control) | `--hist-film` | History features averaged over the whole ring and added to the FiLM conditioning. Tests whether colony-wide fitness inference alone explains a gain. |

All five models were trained in the cloud on 4 CPU cores. They share the data (`lattice_v2`),
the seed (0), the number of steps (6,000) and every other setting: 128 bins, 16 future frames of
8 steps, a history of 3 intervals of 8 steps, width 32, levels 1 2 2 4, batch 32. With the same
seed every variant starts from exactly the baseline's function, because each new block starts as
the identity. The baseline was retrained on this budget because the PR #3 model (`kymo_v2`,
3,000 steps) was undertrained.

| Model | Options | Parameters | Best step (of 6,000) | Best validation loss | Training |
|---|---|---:|---:|---:|---:|
| No attention (baseline) | – | 4.99M | 6,000 | 0.0170 | 3 h 52 min |
| Pooled history (control) | `--hist-film` | 5.00M (+0.3 %) | 6,000 | 0.0170 | 3 h 52 min |
| Temporal attention | `--t-attn` | 5.21M (+4.5 %) | 6,000 | 0.0166 | 3 h 10 min |
| Temporal attention, ±2 bins | `--t-attn --t-attn-window 2` | 5.21M (+4.5 %) | 6,000 | 0.0166 | 4 h 26 min |
| Temporal + angle attention | `--t-attn --a-attn-levels 2` | 5.64M (+13.1 %) | 6,000 | 0.0164 | 3 h 20 min |

The training times are wall-clock times on shared cores: the baseline and the control ran on one
thread each, the attention models on two, two or three runs at a time. They cannot be compared
between rows.

Suite checksum `fa73087b219bf4778f8561b9eead6ed1e45f8dcfce88ba5eb045d6aa212d4d4d`, the same 12
cases and 32 simulator restarts as in PR #3. Each method sampled 32 futures per case. The
whole-trajectory models were scored on 4 threads with nothing else running, so their times per
case can be compared.

### Decision rule

The rule was fixed before the attention variants were scored. A variant goes to the GPU only if
it improves on the baseline in sector births or in survival Brier, without making the
final-fraction W1 or takeover W1 worse, over all 12 cases.

- **Improves:** all three of these hold:
  - the mean paired difference over cases is below zero;
  - its 90 % bootstrap interval lies entirely below zero;
  - the mean improvement is larger than any shift inside the 90 % interval of the baseline
    scored again with another sampling seed. That repeat measures the sampling noise.
- **Worsens:** the 90 % interval lies entirely above zero.

Sector births count as the distance to the simulator's rate, not the raw rate. At 128 bins the
models make fewer births than the simulator (0.22–0.26 against 0.37 per 100 steps), so fewer
births is not automatically better.

All models are sampled with the same noise for a given seed, so the differences between models
are less noisy than the difference between two sampling seeds. The repeat is therefore a
conservative yardstick for sampling noise. Training noise is a separate question: each model was
trained once, so how much two training runs of the same model differ is not measured.

### All 12 cases

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Sector births / 100 steps | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.004 | 0.3 | 0.001 | 1 | 0.37 (simulator) | | |
| No attention (baseline) | 0.017 | 1.0 | 0.023 | 11 | 0.22 (0.6×) | 0.43 | 6.8 |
| Pooled history (control) | 0.015 | 1.0 | 0.020 | 11 | 0.24 (0.7×) | 0.44 | 6.7 |
| Temporal attention | 0.017 | 1.0 | 0.022 | 10 | 0.22 (0.6×) | 0.44 | 8.7 |
| Temporal attention, ±2 bins | 0.016 | 1.0 | 0.021 | 10 | 0.24 (0.6×) | 0.43 | 11.9 |
| Temporal + angle attention | 0.018 | 1.0 | 0.021 | 10 | 0.24 (0.7×) | 0.48 | 9.1 |
| Boundary walk (fitted on lattice_v2) | 0.026 | 5.1 | 0.006 | 27 | 0.59 (1.6×) | 0.65 | 0.1 |
| Step-by-step flow + 3 intervals of history | 0.024 | 2.1 | 0.022 | 16 | 0.21 (0.6×) | 0.78 | 21.6 |
| PR #3 whole-trajectory model (3,000 steps) | 0.040 | 1.7 | 0.030 | 25 | 0.26 (0.7×) | 0.16 | 6.5 |

Each model against the baseline, case by case: the mean difference (negative is better), its
90 % bootstrap interval over cases, and the number of cases better / worse. The last row scores
the baseline again with another sampling seed.

| Variant − baseline | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Distance to the simulator's birth rate |
|---|---|---|---|---|---|
| PR #3 whole-trajectory model (3,000 steps) | +0.023 (+0.014 to +0.038), 0/12 | +0.62 (+0.10 to +1.16), 0/3 | +0.0068 (-0.0006 to +0.0153), 1/6 | +14.5 (+6.0 to +23.8), 3/9 | -0.002 (-0.079 to +0.065), 3/4 |
| Pooled history (control) | -0.002 (-0.003 to -0.001), 8/4 | -0.07 (-0.17 to +0.00), 2/1 | -0.0029 (-0.0059 to -0.0005), 5/1 | -0.0 (-0.9 to +1.0), 8/4 | +0.004 (-0.043 to +0.045), 2/3 |
| Temporal attention | +0.000 (-0.002 to +0.003), 5/7 | -0.06 (-0.17 to -0.00), 3/0 | -0.0013 (-0.0045 to +0.0022), 4/2 | -0.5 (-1.9 to +0.9), 7/5 | -0.008 (-0.041 to +0.022), 3/3 |
| Temporal attention, ±2 bins | -0.001 (-0.002 to +0.001), 7/5 | +0.01 (-0.06 to +0.08), 1/2 | -0.0020 (-0.0039 to -0.0003), 4/1 | -1.2 (-3.4 to +0.9), 8/4 | -0.010 (-0.024 to +0.002), 4/2 |
| Temporal + angle attention | +0.001 (-0.002 to +0.005), 5/7 | +0.00 (-0.04 to +0.05), 2/1 | -0.0024 (-0.0073 to +0.0010), 3/2 | -0.6 (-2.4 to +1.3), 7/5 | -0.026 (-0.059 to +0.002), 4/2 |
| *same baseline, other sampling seed (noise)* | +0.001 (-0.004 to +0.006), 7/5 | +0.00 (-0.06 to +0.06), 1/2 | +0.0036 (-0.0022 to +0.0096), 2/4 | +0.3 (-2.8 to +3.9), 7/5 | -0.006 (-0.024 to +0.012), 4/2 |

### Untreated cases (3)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Sector births / 100 steps | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.004 | – | 0.000 | 0 | 0.42 (simulator) | | |
| No attention (baseline) | 0.019 | – | 0.026 | 4 | 0.20 (0.5×) | 0.42 | 6.8 |
| Pooled history (control) | 0.017 | – | 0.020 | 4 | 0.33 (0.8×) | 0.47 | 6.7 |
| Temporal attention | 0.018 | – | 0.024 | 3 | 0.13 (0.3×) | 0.51 | 8.7 |
| Temporal attention, ±2 bins | 0.021 | – | 0.025 | 1 | 0.23 (0.5×) | 0.46 | 11.9 |
| Temporal + angle attention | 0.024 | – | 0.026 | 2 | 0.15 (0.4×) | 0.29 | 9.1 |
| Boundary walk (fitted on lattice_v2) | 0.013 | – | 0.005 | 3 | 0.87 (2.1×) | 0.75 | 0.1 |
| Step-by-step flow + 3 intervals of history | 0.016 | – | 0.012 | 23 | 0.37 (0.9×) | 0.92 | 21.6 |
| PR #3 whole-trajectory model (3,000 steps) | 0.037 | – | 0.039 | 8 | 0.28 (0.7×) | 0.32 | 6.5 |

### Near-neutral cases (8, |s| < 0.05)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Sector births / 100 steps | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.006 | 0.4 | 0.002 | 1 | 0.55 (simulator) | | |
| No attention (baseline) | 0.022 | 1.6 | 0.029 | 12 | 0.33 (0.6×) | 0.47 | 6.8 |
| Pooled history (control) | 0.020 | 1.5 | 0.025 | 12 | 0.36 (0.7×) | 0.48 | 6.7 |
| Temporal attention | 0.024 | 1.5 | 0.027 | 12 | 0.34 (0.6×) | 0.47 | 8.7 |
| Temporal attention, ±2 bins | 0.022 | 1.6 | 0.026 | 10 | 0.36 (0.6×) | 0.47 | 11.9 |
| Temporal + angle attention | 0.025 | 1.6 | 0.026 | 12 | 0.36 (0.7×) | 0.45 | 9.1 |
| Boundary walk (fitted on lattice_v2) | 0.036 | 7.7 | 0.007 | 39 | 0.86 (1.6×) | 0.55 | 0.1 |
| Step-by-step flow + 3 intervals of history | 0.035 | 3.2 | 0.027 | 13 | 0.32 (0.6×) | 0.69 | 21.6 |
| PR #3 whole-trajectory model (3,000 steps) | 0.049 | 2.5 | 0.037 | 24 | 0.39 (0.7×) | 0.25 | 6.5 |

The paired comparison for every group is printed by `bench_compare.py` (see below).

### Decision

| Variant | Sector births (distance to the simulator) | Survival (Brier) | Final fraction (W1) | Takeover (W1) | Goes to the GPU |
|---|---|---|---|---|---|
| Pooled history (control) | no clear change | better, within sampling noise | better, within sampling noise | no clear change | no |
| Temporal attention | no clear change | no clear change | no clear change | better | no |
| Temporal attention, ±2 bins | no clear change | better, within sampling noise | no clear change | no clear change | no |
| Temporal + angle attention | no clear change | no clear change | no clear change | no clear change | no |

No variant goes to the GPU, so this branch adds no GPU configuration.

### Findings

- **No variant passes.** Over all 12 cases, none changes sector births or survival by more than
  the sampling noise, and none makes the final fraction or takeover worse. Two near misses, neither
  of which counts under the rule:
  - **Temporal + angle attention** brings the birth rate 0.026 per 100 steps closer to the
    simulator's, a little more than the sampling noise (0.024), but its 90 % interval reaches zero
    (−0.059 to +0.002). It does pass on two overlapping subgroups: the 9 treated cases (−0.041,
    −0.079 to −0.005) and the 6 where resistance has a cost. The rule decides on all cases,
    though, and among the 48 subgroup checks (four variants, six groups, two metrics) a couple of
    passes are expected by chance. The change is also upwards (0.22 → 0.24 births per 100 steps,
    against the simulator's 0.37). At 128 bins the models make too few births, while the 512-bin
    GPU model makes too many, so this says nothing about the GPU problem.
  - **Temporal attention** improves takeover by 0.06 steps (−0.17 to −0.002), just beyond the
    sampling noise (0.058). Takeover only guards against harm in the rule, and 0.06 steps is
    small next to the baseline's 1.0.

  The only significant worsening in any subgroup is just as small: the ±2-bin window worsens the
  final fraction by 0.0015 on the 6 cases where resistance is an advantage.
- **The cheap control does at least as well as attention.** Pooled history has the best final
  fraction (0.015) and survival (0.020) of the five models: over all cases, and on the untreated
  and near-neutral cases. It costs no sampling time. Its gains are consistent (final fraction
  better in 8 of 12 cases, both intervals below zero) but smaller than the sampling noise. The
  small gains seen here therefore do not need attention.
- **Training longer was the large gain.** The same model trained for 6,000 instead of 3,000 steps:
  - final fraction 0.040 → 0.017;
  - takeover 1.7 → 1.0 steps;
  - survival 0.030 → 0.023;
  - radius drift 25 → 11 cells;
  - coverage 0.16 → 0.43;
  - fractional bins 9.2 % → 5.7 % (simulator 4.6 %).

  The 3,000-step model is worse on the final fraction in all 12 cases. This shows what a real
  difference looks like in the paired comparison. All five validation losses were still falling
  at step 6,000; the baseline's was 0.0177, 0.0173 and 0.0170 at steps 5,000, 5,500 and 6,000.
- **The 6,000-step models have the best final fraction and takeover of the CPU methods.** They
  reach 0.015–0.018 and 1.0 steps, against 0.024 and 2.1 for the step-by-step model with
  history and 0.026 and 5.1 for the walk. That matches the GPU whole-trajectory model on these
  two scores (0.018 and 1.0 on `cpu_small`). They are still behind it on survival (0.020–0.023
  against 0.010) and coverage (0.43–0.48 against 0.72). The walk still predicts per-sector
  survival best (0.006).
- **Lower validation loss, same scores.** The three attention variants end with a lower
  validation loss than the baseline (0.0164–0.0166 against 0.0170), but none scores measurably
  better. The control has the baseline's validation loss and the best scores.
- **Attention costs sampling time.** Relative to the baseline's time per case (on 4 threads):
  - 1.3 times for temporal attention, with or without angle attention;
  - 1.75 times with the ±2-bin window.
- **Untreated colonies stay the weakest.** Every 6,000-step model is off by 0.017–0.024 on the
  final fraction there. The walk is off by 0.013, and the step-by-step model with history by
  0.016. With 3 cases the bootstrap is unreliable: even the baseline scored twice differs
  "significantly" there (−0.004, −0.006 to −0.001).

### Caveats

- **One training seed per model.** The repeat measures the benchmark's sampling noise only.
- **The angle-attention variant has 13 % more parameters**, the other attention variants 4.5 %.
- **Small groups.** There are 12 cases in all: 8 near-neutral and 3 untreated. Group results are
  reported but not used for the decision.
- **The ground truth is nearly deterministic** given the lattice state (`benchmark.md`). This
  makes coverage pessimistic for every ring-based model.
- **128 bins.** The spurious-sector problem (2.5 times the simulator's rate) was measured on the
  GPU model at 512 bins. At 128 bins the models make too few births rather than too many, so
  births say less here.

### Reproducing

Train the five models (3–4.5 hours each on one or two threads):

```
python scripts/train_kymo.py --data data/lattice_v2 --steps 6000 --seed 0 --log-every 100 --eval-every 500 --threads 1 --out runs/kymo6k_base
python scripts/train_kymo.py --data data/lattice_v2 --steps 6000 --seed 0 --log-every 100 --eval-every 500 --threads 1 --out runs/kymo6k_histfilm --hist-film
python scripts/train_kymo.py --data data/lattice_v2 --steps 6000 --seed 0 --log-every 100 --eval-every 500 --threads 2 --out runs/kymo6k_time --t-attn
python scripts/train_kymo.py --data data/lattice_v2 --steps 6000 --seed 0 --log-every 100 --eval-every 500 --threads 2 --out runs/kymo6k_time_win --t-attn --t-attn-window 2
python scripts/train_kymo.py --data data/lattice_v2 --steps 6000 --seed 0 --log-every 100 --eval-every 500 --threads 2 --out runs/kymo6k_time_angle --t-attn --a-attn-levels 2
```

Score them, score the baseline again with another sampling seed, and compare case by case:

```
python scripts/bench_run.py --suite cpu_small --threads 4 --method kymo:runs/kymo6k_base --method kymo:runs/kymo6k_histfilm --method kymo:runs/kymo6k_time --method kymo:runs/kymo6k_time_win --method kymo:runs/kymo6k_time_angle --method kymo:runs/kymo_v2
python scripts/bench_run.py --suite cpu_small --threads 4 --seed 1 --out results/bench_seed1 --method kymo:runs/kymo6k_base
python scripts/bench_compare.py --suite cpu_small --baseline kymo:kymo6k_base --method kymo:kymo_v2 --method kymo:kymo6k_histfilm --method kymo:kymo6k_time --method kymo:kymo6k_time_win --method kymo:kymo6k_time_angle --repeat results/bench_seed1
```

## GPU models on the `full` suite

Suite checksum `2d2f84f53278cae402f4861bfacec1615f6084d9ad43981c87820bbfc15d0739`. The suite has
48 fresh test colonies with 64 simulator restarts each. Frames are every 4 steps from step 30 to
158, compared at 512 bins. Each method sampled 64 futures per case. All models were trained on
`lattice_v2` (final-radius fingerprint `502d9db29af4e40d`) on one RTX 4090.

Before the run, this machine built `cpu_small` and got the cloud's checksum (`fa73087b…`).
Persistence and the boundary walk reproduce the cloud's `cpu_small` numbers exactly in every
group.

### Models

| Model | Approach | Bins | Parameters | Best step (of 20,000) | Best validation loss | Training |
|---|---|---:|---:|---:|---:|---:|
| `flow_v2` (PR #2) | Step-by-step, growth over the last 2 steps. Trained on Δt 2, 4 and 8, rolled out in steps of 4 | 2,048 | 10.6M | 12,000 | 0.0185 | 27 min |
| `ar_hist_v2_gpu` | Step-by-step, growth over the last 6 intervals of 4 steps. Trained and rolled out at Δt 4 | 2,048 | 10.6M | 18,000 | 0.0116 | 31 min |
| `kymo_v2_gpu` | Whole trajectory: 32 future frames of 4 steps in one sample, same history | 512 | 29.4M | 18,000 | 0.0128 | 2 h 19 min |

The validation losses cannot be compared between rows, because the models are trained on
different inputs and targets. The training times include sharing the machine with the suite builds and benchmark runs.

**Neither new model overfits.**

- **Whole trajectory:** the validation loss levelled off at 0.0130 (step 14,000), 0.0128
  (18,000) and 0.0128 (20,000), with a final training loss of about 0.0104.
- **History model:** the validation loss was 0.0116 from step 16,000 on, with a training loss of
  0.0110.

Both reached their best checkpoint at step 18,000, so longer training would gain little.

### All 48 cases

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.004 | 0.2 | 0.001 | 1 | | |
| Persistence | 0.326 | 25.2 | 0.362 | 242 | 0.06 | 0.0 |
| Boundary walk (fitted on lattice_v2) | 0.049 | 6.4 | 0.038 | 41 | 0.53 | 0.1 |
| Step-by-step flow (PR #2, `flow_v2`) | 0.040 | 1.7 | 0.018 | 36 | 0.67 | 11.3 |
| Step-by-step + 6 intervals of history | **0.023** | **0.6** | **0.011** | 14 | 0.78 | 11.4 |
| Whole trajectory (kymograph) | 0.028 | 0.9 | **0.011** | **12** | 0.80 | 2.7 |

### Near-neutral cases (32, |s| < 0.05)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|---:|
| *noise floor* | 0.006 | 0.2 | 0.002 | 2 | |
| Persistence | 0.404 | 22.1 | 0.373 | 191 | 0.00 |
| Boundary walk | 0.066 | 8.9 | 0.020 | 58 | 0.42 |
| Step-by-step flow (`flow_v2`) | 0.058 | 2.5 | 0.024 | 41 | 0.57 |
| Step-by-step + history | **0.032** | **0.9** | 0.016 | 18 | 0.72 |
| Whole trajectory | 0.038 | 1.2 | **0.014** | **14** | 0.73 |

### Moderate cases (16, 0.05 ≤ |s| < 0.15)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|---:|
| *noise floor* | 0.0004 | 0.01 | 0 | 0.2 | |
| Persistence | 0.168 | 31.4 | 0.333 | 345 | 0.19 |
| Boundary walk | 0.016 | 1.3 | 0.089 | 7 | 0.75 |
| Step-by-step flow (`flow_v2`) | **0.003** | 0.07 | **0.000** | 28 | 0.88 |
| Step-by-step + history | 0.004 | **0.03** | 0.001 | **6** | 0.91 |
| Whole trajectory | 0.007 | 0.12 | 0.002 | **6** | 0.94 |

### Treated cases (39)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|---:|
| *noise floor* | 0.005 | 0.2 | 0.001 | 2 | |
| Persistence | 0.344 | 25.2 | 0.366 | 296 | 0.08 |
| Boundary walk | 0.054 | 6.4 | 0.046 | 50 | 0.55 |
| Step-by-step flow (`flow_v2`) | 0.042 | 1.7 | 0.022 | 30 | 0.65 |
| Step-by-step + history | **0.023** | **0.6** | 0.014 | 16 | 0.80 |
| Whole trajectory | 0.024 | 0.9 | **0.011** | **13** | 0.86 |

### Untreated cases (9)

| Method | Final fraction (W1) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|
| *noise floor* | 0.002 | 0.0004 | 0.1 | |
| Persistence | 0.248 | 0.347 | 9 | 0.00 |
| Boundary walk | 0.028 | 0.009 | **2** | 0.43 |
| Step-by-step flow (`flow_v2`) | 0.029 | **0.0004** | 62 | 0.78 |
| Step-by-step + history | **0.020** | 0.0006 | 7 | 0.72 |
| Whole trajectory | 0.043 | 0.011 | 5 | 0.56 |

### Resistance favoured (24, p_S/p_R < 1)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|---:|
| *noise floor* | 0.001 | 0.4 | 0.001 | 0.3 | |
| Persistence | 0.499 | 54.5 | 0.015 | 30 | 0.00 |
| Boundary walk | 0.047 | 13.8 | 0.012 | 46 | 0.38 |
| Step-by-step flow (`flow_v2`) | 0.020 | 3.7 | **0.002** | 34 | 0.70 |
| Step-by-step + history | **0.012** | **1.3** | **0.002** | 13 | 0.77 |
| Whole trajectory | 0.020 | 1.9 | 0.006 | **6** | 0.73 |

### Resistance costly (24, p_S/p_R > 1)

No colony in this group reaches 90 % resistant before step 158, in the simulator or in any
method, so the takeover column is left out.

| Method | Final fraction (W1) | Survival (Brier) | Radius drift (cells) | Coverage 80 % |
|---|---:|---:|---:|---:|
| *noise floor* | 0.007 | 0.002 | 2 | |
| Persistence | 0.153 | 0.778 | 454 | 0.12 |
| Boundary walk | 0.052 | 0.071 | 36 | 0.68 |
| Step-by-step flow (`flow_v2`) | 0.059 | 0.036 | 39 | 0.65 |
| Step-by-step + history | **0.033** | 0.023 | **15** | 0.79 |
| Whole trajectory | 0.036 | **0.016** | 17 | 0.88 |

### Diagnostics (all 48 cases)

| | Fractional bins | Spread of final fraction (10–90 %) | New sectors per frame | Mean radius bias (cells) | Mean takeover bias (steps) |
|---|---:|---:|---:|---:|---:|
| *simulator* | 0.014 | 0.040 | 0.03 | | |
| Boundary walk | 0.016 | 0.051 | 0.08 | −39 | +6.4 |
| Step-by-step flow (`flow_v2`) | 0.013 | 0.052 | 0.02 | +15 | +1.4 |
| Step-by-step + history | 0.013 | 0.053 | 0.03 | −13 | +0.2 |
| Whole trajectory | 0.015 | 0.063 | 0.08 | +0.3 | +0.1 |

### The GPU models on `cpu_small`, next to the CPU models

Same 12 cases and 32 members as in PR #3. The CPU models were trained in the cloud on 4 cores.

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor / simulator* | 0.004 | 0.3 | 0.001 | 1 | | 0.046 |
| Boundary walk | 0.026 | 5.1 | **0.006** | 27 | 0.65 | 0.050 |
| CPU: step-by-step flow (`ar_v2`) | 0.034 | 2.4 | 0.020 | 37 | 0.71 | 0.046 |
| CPU: step-by-step + 3 intervals of history (`ar_hist_v2`) | 0.024 | 2.1 | 0.022 | 16 | 0.78 | 0.047 |
| CPU: whole trajectory (`kymo_v2`) | 0.040 | 1.7 | 0.030 | 25 | 0.16 | 0.092 |
| GPU: step-by-step flow (`flow_v2`) | 0.031 | 2.0 | 0.015 | 32 | 0.75 | 0.045 |
| GPU: step-by-step + 6 intervals of history | 0.021 | **0.5** | 0.013 | 11 | 0.77 | 0.046 |
| GPU: whole trajectory | **0.018** | 1.0 | 0.010 | **5** | 0.72 | 0.046 |

### Findings

- **Both new models beat everything run so far.**
  - Over all 48 colonies, the step-by-step model with history has the lowest final-fraction
    error (0.023, against a noise floor of 0.004) and the lowest takeover error (0.6 steps).
  - The whole-trajectory model is close behind (0.028 and 0.9 steps) and has the lowest radius
    drift (12 cells).
  - Both cut the sector-survival error of `flow_v2` by about 40 % (0.011 against 0.018).
- **The GPU run fixes the whole-trajectory model's CPU weaknesses.** CPU numbers are from
  `cpu_small`:
  - **Blurry fronts:** fixed. 4.6 % fractional bins on `cpu_small`, the same as the simulator
    (CPU: 9.2 %). On `full`, 1.5 % against the simulator's 1.4 %.
  - **Too-narrow ensembles:** fixed. Coverage is 0.72 on `cpu_small` and 0.80 on `full` (CPU:
    0.16). The spread is now somewhat too wide: its 10–90 % range of the final fraction is
    1.6 times the simulator's.
  - **Final fraction:** 0.018 on `cpu_small`, the best of any method there (CPU: 0.040), and 0.028
    on `full`.
  - **Sector survival:** 0.010 on `cpu_small` (CPU: 0.030) and 0.011 on `full`, level with the
    history model.
  - **Radius:** drift 5 cells on `cpu_small` (CPU: 25). On `full` the mean bias is +0.3 cells.
- **What still does not work in the whole-trajectory model:**
  - **Untreated colonies** are its weak spot:
    - final fraction 0.043, worse than the walk (0.028) and the history model (0.020);
    - survival 0.011, against 0.0006 for the history model;
    - coverage 0.56.
  - **The history model is better on most single colonies.** Its final fraction is closer in 28
    of 48 colonies, the whole-trajectory model's in 15. For survival it is 22 against 8 of 44.
    - The whole-trajectory model's mean survival only matches because it has fewer large
      failures.
    - Its median survival error (0.003) is more than 10 times the history model's (0.0002).
  - **New sectors:** it creates sectors from nothing about 2.5 times as often as the simulator
    (0.08 against 0.03 new sectors per frame).
  - **Moderate colonies:** the simulator is nearly deterministic here, and the model's spread is
    20 times the simulator's. This is still small in absolute terms (0.020 against 0.001).
- **History still helps at 2,048 bins.** From `flow_v2` to the history model:
  - final fraction 0.040 → 0.023;
  - takeover 1.7 → 0.6 steps;
  - survival 0.018 → 0.011;
  - radius drift 36 → 14 cells;
  - coverage 0.67 → 0.78.

  The untreated radius drift seen in the PR #2 calibration (62 cells here) falls to 7 cells.
  Per colony, the history model's final fraction is closer in 21 of 48 colonies and worse in 10.
  The other 17 are tied, mostly moderate colonies where both are exact.

  This control differs from `flow_v2` in two ways: 6 intervals of history, and training on Δt 4
  only instead of 2, 4 and 8. So it is not a clean history-only ablation.
- **The boundary walk is beaten on average but not on every colony.**
  - On `full`, every flow model beats it on the mean of every headline metric. The walk scores
    0.049 on final fraction, 6.4 steps on takeover and 0.038 on survival.
  - Per colony, its final fraction is closer than the whole-trajectory model's in 22 of 48
    colonies (the model is closer in 24). Against the history model it is 9 against 29.
  - Most of each method's error comes from a few near-neutral colonies: the six worst cases
    account for 43 % (walk) to 67 % (history model) of the total final-fraction error.
  - The walk is still best on the radius of untreated colonies (2 cells). On `cpu_small`, at
    128 bins, it is still best on sector survival (0.006 against at least 0.010).
- **The walk's survival score depends on the evaluation resolution:** 0.006 at 128 bins
  (`cpu_small`), 0.038 at 512 bins (`full`).
  - Running the walk at 1,024 or 2,048 bins instead of 512 does not help (0.035 and 0.029). The
    final fraction gets slightly worse (0.055 and 0.058).
  - So the `full` suite does not handicap it; finer sectors are simply harder for it.
- **Speed** on an idle RTX 4090, 64 futures per colony:
  - whole trajectory 2.7 s per colony;
  - history model 11.4 s;
  - `flow_v2` 11.3 s.

  The whole-trajectory model is about 4 times faster than the step-by-step models. Those two
  take the same time, because both roll out 32 steps of 4 with 20 Euler steps each.
- **The ground truth is still nearly deterministic** given the lattice state (open question in
  [`benchmark.md`](benchmark.md)). On moderate colonies the simulator's 10–90 % range of the final
  fraction is 0.001, so coverage there says little.

### What had to change to run the full suite

The two baselines always worked at 256 bins, which cannot be pooled to the full suite's 512
evaluation bins, so `bench_run.py` failed on `full`. They now run at 256 bins or at the
evaluation resolution, whichever is larger. That is 256 on `cpu_small`, so those numbers are
unchanged, and 512 on `full`. The walk is fitted at the resolution it predicts at:
α = 0.58 and D = 5.4 at 512 bins, against α = 0.67 and D = 16.7 at 256 bins. The suite
definitions are unchanged.

## CPU models on `cpu_small` (PR #3)

Suite checksum `fa73087b219bf4778f8561b9eead6ed1e45f8dcfce88ba5eb045d6aa212d4d4d`. All three new models were trained in the cloud on 4 CPU cores,
on the regenerated `lattice_v2` (384 training colonies; final-radius fingerprint
`502d9db29af4e40d`). Each method sampled 32 futures per case. Lower is better except for coverage,
where 0.8 is ideal.

### All 12 cases

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.004 | 0.3 | 0.001 | 1 | | |
| Persistence | 0.305 | 30.3 | 0.259 | 195 | 0.00 | 0.0 |
| Boundary walk (fitted on lattice_v2) | 0.026 | 5.1 | 0.006 | 27 | 0.65 | 0.1 |
| Step-by-step flow, PR #1 model (lattice_v1) | 0.061 | 2.9 | 0.023 | 35 | 0.55 | 73.7 |
| Step-by-step flow (lattice_v2) | 0.034 | 2.4 | 0.020 | 37 | 0.71 | 56.7 |
| Step-by-step flow + 3 intervals of history | 0.024 | 2.1 | 0.022 | 16 | 0.78 | 33.1 |
| Whole trajectory (kymograph flow) | 0.040 | 1.7 | 0.030 | 25 | 0.16 | 4.4 |

### Near-neutral cases (8, |s| < 0.05)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.006 | 0.4 | 0.002 | 1 | | |
| Persistence | 0.357 | 32.2 | 0.324 | 136 | 0.00 | 0.0 |
| Boundary walk (fitted on lattice_v2) | 0.036 | 7.7 | 0.007 | 39 | 0.55 | 0.1 |
| Step-by-step flow, PR #1 model (lattice_v1) | 0.090 | 4.3 | 0.029 | 40 | 0.40 | 73.7 |
| Step-by-step flow (lattice_v2) | 0.050 | 3.7 | 0.025 | 46 | 0.60 | 56.7 |
| Step-by-step flow + 3 intervals of history | 0.035 | 3.2 | 0.027 | 13 | 0.69 | 33.1 |
| Whole trajectory (kymograph flow) | 0.049 | 2.5 | 0.037 | 24 | 0.25 | 4.4 |

### Findings

- **The benchmark separates the methods clearly.** The noise floor on the final resistant
  fraction is 0.004. The best models reach 0.024–0.04, and persistence 0.31.
- **Longer history is the largest single gain for the step-by-step model.** Same data and same
  size, but 3 intervals of 8 steps of past growth instead of the last 2 steps:
  - final fraction 0.034 → 0.024;
  - radius drift 37 → 16 cells;
  - takeover 2.4 → 2.1 steps;
  - coverage 0.71 → 0.78.

  On colonies where resistance is an advantage, it reaches 0.011, against a noise floor of 0.002.
- **The whole-trajectory model** (one sample per future):
  - **Better:** the best takeover timing (1.7 steps, 2.5 on near-neutral cases), and 8–13× faster
    sampling.
  - **Worse:** the final fraction (0.040), per-sector survival, and ensemble width (coverage
    0.16).
  - **Blurrier:** 9 % of its bins are fractional, against 4.6 % in the simulator.
  - Its validation loss was still falling at the end (0.030 → 0.025 over the last 500 steps).
    On CPU it is undertrained, so the GPU run decides how far it gets.
- **The fitted boundary walk is still best** on per-sector survival (Brier 0.006 vs ≥ 0.020 for
  every flow model), on colonies where resistance has a cost, and on the untreated radius
  (3 cells). The flow models get the overall fraction and timing right, but not yet which
  individual sector survives.
- **The ground truth is nearly deterministic** given the lattice state (see `benchmark.md`), so
  coverage scores are pessimistic for ring-based methods.
- **All CPU models were still improving** at their last checkpoint. Treat these numbers as a
  baseline for the GPU runs, not as final.

### Full report by group

#### all (12 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00428 | 0.27 | 0.0014 | 0.974 | | | |
| ar:ar_hist_v2 | 0.0236 | 2.11 | 0.022 | 15.7 | 0.78 | 0.047 | 33.1 |
| ar:ar_v2 | 0.0341 | 2.44 | 0.0197 | 37.4 | 0.71 | 0.046 | 56.7 |
| ar:flow_v1 | 0.0609 | 2.89 | 0.0232 | 34.7 | 0.55 | 0.042 | 73.7 |
| kymo:kymo_v2 | 0.0404 | 1.66 | 0.0299 | 25.2 | 0.16 | 0.092 | 4.4 |
| persistence | 0.305 | 30.3 | 0.259 | 195 | 0.00 | 0.129 | 0.0 |
| walk:lattice_v2 | 0.0262 | 5.13 | 0.00572 | 27.1 | 0.65 | 0.050 | 0.1 |

#### near-neutral (8 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00633 | 0.406 | 0.00175 | 1.43 | | | |
| ar:ar_hist_v2 | 0.0346 | 3.17 | 0.0275 | 13.4 | 0.69 | 0.054 | 33.1 |
| ar:ar_v2 | 0.0504 | 3.66 | 0.0246 | 46.5 | 0.60 | 0.053 | 56.7 |
| ar:flow_v1 | 0.0904 | 4.34 | 0.029 | 40.1 | 0.40 | 0.050 | 73.7 |
| kymo:kymo_v2 | 0.0493 | 2.49 | 0.0374 | 23.8 | 0.25 | 0.107 | 4.4 |
| persistence | 0.357 | 32.2 | 0.324 | 136 | 0.00 | 0.146 | 0.0 |
| walk:lattice_v2 | 0.0361 | 7.68 | 0.00715 | 39.5 | 0.55 | 0.060 | 0.1 |

#### untreated (3 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00377 | – | 0.000237 | 0.142 | | | |
| ar:ar_hist_v2 | 0.0163 | – | 0.012 | 23.4 | 0.92 | 0.079 | 33.1 |
| ar:ar_v2 | 0.0387 | – | 0.0202 | 35 | 0.85 | 0.079 | 56.7 |
| ar:flow_v1 | 0.127 | – | 0.00408 | 24.3 | 0.45 | 0.062 | 73.7 |
| kymo:kymo_v2 | 0.0368 | – | 0.0391 | 7.58 | 0.32 | 0.132 | 4.4 |
| persistence | 0.285 | – | 0.336 | 10.3 | 0.00 | 0.151 | 0.0 |
| walk:lattice_v2 | 0.0133 | – | 0.00502 | 2.95 | 0.75 | 0.081 | 0.1 |

#### resistant favoured (6 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.0022 | 0.287 | 0.000118 | 0.19 | | | |
| ar:ar_hist_v2 | 0.0106 | 2.74 | 0.00601 | 6.91 | 0.95 | 0.074 | 33.1 |
| ar:ar_v2 | 0.0326 | 2.63 | 0.0101 | 47.8 | 0.75 | 0.074 | 56.7 |
| ar:flow_v1 | 0.0802 | 4.09 | 0.00204 | 40.5 | 0.55 | 0.066 | 73.7 |
| kymo:kymo_v2 | 0.0268 | 2.54 | 0.0176 | 13.3 | 0.16 | 0.116 | 4.4 |
| persistence | 0.436 | 53.9 | 0.00109 | 47.2 | 0.00 | 0.177 | 0.0 |
| walk:lattice_v2 | 0.0331 | 3.2 | 0.00259 | 25.8 | 0.54 | 0.076 | 0.1 |

#### resistant costly (6 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00636 | 0.257 | 0.00332 | 1.76 | | | |
| ar:ar_hist_v2 | 0.0365 | 1.62 | 0.046 | 24.6 | 0.61 | 0.020 | 33.1 |
| ar:ar_v2 | 0.0357 | 2.29 | 0.034 | 27 | 0.68 | 0.018 | 56.7 |
| ar:flow_v1 | 0.0416 | 1.94 | 0.0549 | 28.9 | 0.55 | 0.018 | 73.7 |
| kymo:kymo_v2 | 0.0541 | 0.954 | 0.0484 | 37.2 | 0.17 | 0.068 | 4.4 |
| persistence | 0.174 | 11.5 | 0.646 | 343 | 0.00 | 0.081 | 0.0 |
| walk:lattice_v2 | 0.0193 | 6.67 | 0.0104 | 28.4 | 0.75 | 0.025 | 0.1 |

#### treated (9 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00446 | 0.27 | 0.0019 | 1.25 | | | |
| ar:ar_hist_v2 | 0.026 | 2.11 | 0.0263 | 13.2 | 0.74 | 0.036 | 33.1 |
| ar:ar_v2 | 0.0326 | 2.44 | 0.0194 | 38.2 | 0.67 | 0.035 | 56.7 |
| ar:flow_v1 | 0.0387 | 2.89 | 0.0314 | 38.2 | 0.58 | 0.035 | 73.7 |
| kymo:kymo_v2 | 0.0417 | 1.66 | 0.026 | 31.1 | 0.11 | 0.078 | 4.4 |
| persistence | 0.312 | 30.3 | 0.226 | 257 | 0.00 | 0.122 | 0.0 |
| walk:lattice_v2 | 0.0305 | 5.13 | 0.00601 | 35.2 | 0.61 | 0.040 | 0.1 |

#### moderate (4 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.000198 | 0 | 0 | 0.0623 | | | |
| ar:ar_hist_v2 | 0.00145 | 0.00679 | 0 | 20.4 | 0.98 | 0.033 | 33.1 |
| ar:ar_v2 | 0.0016 | 0 | 0 | 19.3 | 0.94 | 0.032 | 56.7 |
| ar:flow_v1 | 0.00196 | 0 | 0 | 23.8 | 0.84 | 0.025 | 73.7 |
| kymo:kymo_v2 | 0.0227 | 0 | 0 | 28.1 | 0.00 | 0.062 | 4.4 |
| persistence | 0.201 | 26.7 | 0 | 312 | 0.00 | 0.094 | 0.0 |
| walk:lattice_v2 | 0.00624 | 0.0185 | 0 | 2.41 | 0.83 | 0.032 | 0.1 |
