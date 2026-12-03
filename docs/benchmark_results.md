# Benchmark results: `cpu_small`, CPU models trained on `lattice_v2`

Suite checksum `fa73087b219bf4778f8561b9eead6ed1e45f8dcfce88ba5eb045d6aa212d4d4d`. All three new models were trained in the cloud on 4 CPU cores,
on the regenerated `lattice_v2` (384 training colonies; final-radius fingerprint
`502d9db29af4e40d`). Each method sampled 32 futures per case. Lower is better except for coverage,
where 0.8 is ideal.

## All 12 cases

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.004 | 0.3 | 0.001 | 1 | | |
| Persistence | 0.305 | 30.3 | 0.259 | 195 | 0.00 | 0.0 |
| Boundary walk (fitted on lattice_v2) | 0.026 | 5.1 | 0.006 | 27 | 0.65 | 0.1 |
| Step-by-step flow, PR #1 model (lattice_v1) | 0.061 | 2.9 | 0.023 | 35 | 0.55 | 73.7 |
| Step-by-step flow (lattice_v2) | 0.034 | 2.4 | 0.020 | 37 | 0.71 | 56.7 |
| Step-by-step flow + 3 intervals of history | 0.024 | 2.1 | 0.022 | 16 | 0.78 | 33.1 |
| Whole trajectory (kymograph flow) | 0.040 | 1.7 | 0.030 | 25 | 0.16 | 4.4 |

## Near-neutral cases (8, |s| < 0.05)

| Method | Final fraction (W1) | Takeover (W1, steps) | Survival (Brier) | Radius drift (cells) | Coverage 80 % | s / case |
|---|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.006 | 0.4 | 0.002 | 1 | | |
| Persistence | 0.357 | 32.2 | 0.324 | 136 | 0.00 | 0.0 |
| Boundary walk (fitted on lattice_v2) | 0.036 | 7.7 | 0.007 | 39 | 0.55 | 0.1 |
| Step-by-step flow, PR #1 model (lattice_v1) | 0.090 | 4.3 | 0.029 | 40 | 0.40 | 73.7 |
| Step-by-step flow (lattice_v2) | 0.050 | 3.7 | 0.025 | 46 | 0.60 | 56.7 |
| Step-by-step flow + 3 intervals of history | 0.035 | 3.2 | 0.027 | 13 | 0.69 | 33.1 |
| Whole trajectory (kymograph flow) | 0.049 | 2.5 | 0.037 | 24 | 0.25 | 4.4 |

## Findings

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

## Full report by group

## all (12 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00428 | 0.27 | 0.0014 | 0.974 | | | |
| ar:ar_hist_v2 | 0.0236 | 2.11 | 0.022 | 15.7 | 0.78 | 0.047 | 33.1 |
| ar:ar_v2 | 0.0341 | 2.44 | 0.0197 | 37.4 | 0.71 | 0.046 | 56.7 |
| ar:flow_v1 | 0.0609 | 2.89 | 0.0232 | 34.7 | 0.55 | 0.042 | 73.7 |
| kymo:kymo_v2 | 0.0404 | 1.66 | 0.0299 | 25.2 | 0.16 | 0.092 | 4.4 |
| persistence | 0.305 | 30.3 | 0.259 | 195 | 0.00 | 0.129 | 0.0 |
| walk:lattice_v2 | 0.0262 | 5.13 | 0.00572 | 27.1 | 0.65 | 0.050 | 0.1 |

## near-neutral (8 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00633 | 0.406 | 0.00175 | 1.43 | | | |
| ar:ar_hist_v2 | 0.0346 | 3.17 | 0.0275 | 13.4 | 0.69 | 0.054 | 33.1 |
| ar:ar_v2 | 0.0504 | 3.66 | 0.0246 | 46.5 | 0.60 | 0.053 | 56.7 |
| ar:flow_v1 | 0.0904 | 4.34 | 0.029 | 40.1 | 0.40 | 0.050 | 73.7 |
| kymo:kymo_v2 | 0.0493 | 2.49 | 0.0374 | 23.8 | 0.25 | 0.107 | 4.4 |
| persistence | 0.357 | 32.2 | 0.324 | 136 | 0.00 | 0.146 | 0.0 |
| walk:lattice_v2 | 0.0361 | 7.68 | 0.00715 | 39.5 | 0.55 | 0.060 | 0.1 |

## untreated (3 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00377 | – | 0.000237 | 0.142 | | | |
| ar:ar_hist_v2 | 0.0163 | – | 0.012 | 23.4 | 0.92 | 0.079 | 33.1 |
| ar:ar_v2 | 0.0387 | – | 0.0202 | 35 | 0.85 | 0.079 | 56.7 |
| ar:flow_v1 | 0.127 | – | 0.00408 | 24.3 | 0.45 | 0.062 | 73.7 |
| kymo:kymo_v2 | 0.0368 | – | 0.0391 | 7.58 | 0.32 | 0.132 | 4.4 |
| persistence | 0.285 | – | 0.336 | 10.3 | 0.00 | 0.151 | 0.0 |
| walk:lattice_v2 | 0.0133 | – | 0.00502 | 2.95 | 0.75 | 0.081 | 0.1 |

## resistant favoured (6 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.0022 | 0.287 | 0.000118 | 0.19 | | | |
| ar:ar_hist_v2 | 0.0106 | 2.74 | 0.00601 | 6.91 | 0.95 | 0.074 | 33.1 |
| ar:ar_v2 | 0.0326 | 2.63 | 0.0101 | 47.8 | 0.75 | 0.074 | 56.7 |
| ar:flow_v1 | 0.0802 | 4.09 | 0.00204 | 40.5 | 0.55 | 0.066 | 73.7 |
| kymo:kymo_v2 | 0.0268 | 2.54 | 0.0176 | 13.3 | 0.16 | 0.116 | 4.4 |
| persistence | 0.436 | 53.9 | 0.00109 | 47.2 | 0.00 | 0.177 | 0.0 |
| walk:lattice_v2 | 0.0331 | 3.2 | 0.00259 | 25.8 | 0.54 | 0.076 | 0.1 |

## resistant costly (6 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00636 | 0.257 | 0.00332 | 1.76 | | | |
| ar:ar_hist_v2 | 0.0365 | 1.62 | 0.046 | 24.6 | 0.61 | 0.020 | 33.1 |
| ar:ar_v2 | 0.0357 | 2.29 | 0.034 | 27 | 0.68 | 0.018 | 56.7 |
| ar:flow_v1 | 0.0416 | 1.94 | 0.0549 | 28.9 | 0.55 | 0.018 | 73.7 |
| kymo:kymo_v2 | 0.0541 | 0.954 | 0.0484 | 37.2 | 0.17 | 0.068 | 4.4 |
| persistence | 0.174 | 11.5 | 0.646 | 343 | 0.00 | 0.081 | 0.0 |
| walk:lattice_v2 | 0.0193 | 6.67 | 0.0104 | 28.4 | 0.75 | 0.025 | 0.1 |

## treated (9 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.00446 | 0.27 | 0.0019 | 1.25 | | | |
| ar:ar_hist_v2 | 0.026 | 2.11 | 0.0263 | 13.2 | 0.74 | 0.036 | 33.1 |
| ar:ar_v2 | 0.0326 | 2.44 | 0.0194 | 38.2 | 0.67 | 0.035 | 56.7 |
| ar:flow_v1 | 0.0387 | 2.89 | 0.0314 | 38.2 | 0.58 | 0.035 | 73.7 |
| kymo:kymo_v2 | 0.0417 | 1.66 | 0.026 | 31.1 | 0.11 | 0.078 | 4.4 |
| persistence | 0.312 | 30.3 | 0.226 | 257 | 0.00 | 0.122 | 0.0 |
| walk:lattice_v2 | 0.0305 | 5.13 | 0.00601 | 35.2 | 0.61 | 0.040 | 0.1 |

## moderate (4 cases)

| Method | Final resistant fraction (W1) | Takeover time (W1, steps) | Sector survival (Brier) | Radius drift (cells) | Coverage 80 % | Fractional bins | s / case |
|---|---:|---:|---:|---:|---:|---:|---:|
| *noise floor* | 0.000198 | 0 | 0 | 0.0623 | | | |
| ar:ar_hist_v2 | 0.00145 | 0.00679 | 0 | 20.4 | 0.98 | 0.033 | 33.1 |
| ar:ar_v2 | 0.0016 | 0 | 0 | 19.3 | 0.94 | 0.032 | 56.7 |
| ar:flow_v1 | 0.00196 | 0 | 0 | 23.8 | 0.84 | 0.025 | 73.7 |
| kymo:kymo_v2 | 0.0227 | 0 | 0 | 28.1 | 0.00 | 0.062 | 4.4 |
| persistence | 0.201 | 26.7 | 0 | 312 | 0.00 | 0.094 | 0.0 |
| walk:lattice_v2 | 0.00624 | 0.0185 | 0 | 2.41 | 0.83 | 0.032 | 0.1 |

