# Running the next step on a Windows GPU machine

The scripts run unchanged on Windows. Training, calibration and the rollout ablation take
`--device auto|cuda|cpu`; the default `auto` uses the GPU when PyTorch sees one. The data
generation and the simulator restarts run on CPU and use all cores you give them
(`--workers`).

## 1. Set up once

Install [Git for Windows](https://git-scm.com/download/win) and
[Miniconda](https://docs.anaconda.com/miniconda/). Then open the **Anaconda Prompt** (or
PowerShell after `conda init powershell`).

1. Clone the repository and switch to the working branch:

   ```
   git clone https://github.com/jonakayser/RangeExpansionFlowMatching.git
   cd RangeExpansionFlowMatching
   git checkout claude/sleepy-pasteur-lqlx8j
   ```

2. Create the environment:

   ```
   conda create -n refm python=3.12 -y
   conda activate refm
   ```

3. Check which CUDA version the driver supports:

   ```
   nvidia-smi
   ```

4. Install PyTorch for that CUDA version. The selector on <https://pytorch.org/get-started/locally/>
   gives the exact command. For CUDA 12.6 it is:

   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```

5. Install the project:

   ```
   pip install -e ".[dev]"
   ```

6. Check that PyTorch sees the GPU:

   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

7. Run the tests. Two of them are skipped unless a spatial_prediction checkout sits next to
   this repository or `SPATIAL_PREDICTION_ROOT` points to one.

   ```
   python -m pytest
   ```

## 2. Generate data (CPU)

Use roughly one worker per physical core. The same seeds give the same colonies as in the
cloud run.

- **The dataset used so far** (160 colonies, about 35 core-minutes per 60 colonies):

  ```
  python scripts/generate_lattice_dataset.py --out data/lattice_v1 --n 160 --workers 8
  ```

- **Suggested next dataset.** More colonies, and a narrower fitness range so that
  near-neutral colonies, whose fates are genuinely random, are no longer a small minority:

  ```
  python scripts/generate_lattice_dataset.py --out data/lattice_v2 --n 480 --workers 8 --set proliferation_ratio_low=0.85 proliferation_ratio_high=1.15
  ```

The run is resumable: if it stops, start the same command again and finished colonies are
skipped.

## 3. Train on the GPU

The rings are stored at 2,048 bins, so the GPU run can use full resolution. Start with a short
run to measure the speed:

```
python scripts/train_flow.py --data data/lattice_v2 --out runs/speedtest --n-bins 2048 --width 64 --mults 1 2 2 4 4 --batch-size 64 --steps 200 --log-every 50 --eval-every 200 --device cuda
```

On an RTX 4090 this takes about 0.08 s per step (10.6M parameters). Then the real run:

```
python scripts/train_flow.py --data data/lattice_v2 --out runs/flow_v2 --n-bins 2048 --width 64 --mults 1 2 2 4 4 --batch-size 64 --steps 20000 --warmup 1000 --log-every 200 --eval-every 2000 --cond-noise 0.02 --device cuda
```

A 40,000-step run on `lattice_v2` reached its lowest validation loss (0.0185) at step 20,000
and then rose slowly (0.0189 at 40,000) while the training loss kept falling, so 20,000 steps
is enough for this dataset. That takes about 26 minutes on an RTX 4090.

The number of `--mults` entries is the number of U-Net levels. The bin count must be divisible
by 2 for every level after the first (2048 / 16 = 128 bins at the bottleneck here). At every
evaluation, the EMA weights are saved to `runs/flow_v2/model.pt` if the validation loss is the
lowest so far. `config.json` is written at the start, so a run can be stopped early.

## 4. Calibrate and export

1. Treated scenario: full treatment from step 80.

   ```
   python scripts/calibrate.py --data data/lattice_v2 --model runs/flow_v2 --colonies 12 --members 64 --workers 8 --device cuda
   ```

2. Untreated scenario, from step 30:

   ```
   python scripts/calibrate.py --data data/lattice_v2 --model runs/flow_v2 --colonies 12 --members 64 --workers 8 --start 30 --treat-from 100000 --out runs/flow_v2/calibration_untreated --device cuda
   ```

3. Results for the review page:

   ```
   python scripts/export_review.py --data data/lattice_v2 --model runs/flow_v2 --out review_v2.json --n-bins 512 --members 1
   ```

   `--n-bins 512` sets the display resolution and `--members 1` keeps one ensemble member per
   calibration colony. Together they keep the file at about 10 MB.

4. The worked example for the "How the model works" tab:

   ```
   python scripts/export_model_explainer.py --data data/lattice_v2 --model runs/flow_v2 --out explainer_v2.json
   ```

The two JSON files are all the review page needs.

## 5. Benchmark and the whole-trajectory model

See [`benchmark.md`](benchmark.md) for what the benchmark measures. On the GPU machine, use the
`full` suite: 48 test colonies with 64 simulator restarts each, frames every 4 steps,
compared at 512 bins.

1. Check that this machine tests the same thing as the cloud. Build the small suite and compare
   `suite_checksum` in `data/bench/cpu_small/manifest.json` with the value in
   [`benchmark_results.md`](benchmark_results.md) (`fa73087b…`). Then build the ground truth of
   the full suite. Both run on CPU, so give them most of the cores. They can run while a model
   trains on the GPU. With 20 workers on an i9-13900 the small suite takes about 6 minutes and
   the full suite about an hour.

   ```
   python scripts/bench_build.py --suite cpu_small --workers 20
   python scripts/bench_build.py --suite full --workers 20
   ```

2. Train the whole-trajectory (kymograph) model at GPU size: 32 frames of 4 steps, 512 bins, a
   history of 6 intervals of 4 steps (24 steps, as on CPU). This takes about 0.32 s per step on an
   RTX 4090, so a little under 2 hours.

   ```
   python scripts/train_kymo.py --data data/lattice_v2 --out runs/kymo_v2_gpu --n-bins 512 --frames 32 --dt 4 --history 6 --width 64 --mults 1 2 2 4 4 --batch-size 32 --steps 20000 --warmup 1000 --log-every 200 --eval-every 2000 --device cuda
   ```

3. Train the step-by-step control with the same history at 2,048 bins (about 0.09 s per step).
   It must use `--history-dt 4`: the full suite outputs every 4 steps, and a history model rolls
   out in steps of its history interval.

   ```
   python scripts/train_flow.py --data data/lattice_v2 --out runs/ar_hist_v2_gpu --n-bins 2048 --width 64 --mults 1 2 2 4 4 --batch-size 64 --steps 20000 --warmup 1000 --log-every 200 --eval-every 2000 --cond-noise 0.02 --history 6 --history-dt 4 --strides 2 --device cuda
   ```

4. Run all methods on the suite. `runs/flow_v2` is the step-by-step model from the first GPU run.

   ```
   python scripts/bench_run.py --suite full --device cuda --method persistence --method walk:data/lattice_v2 --method ar:runs/flow_v2 --method ar:runs/ar_hist_v2_gpu --method kymo:runs/kymo_v2_gpu
   ```

   To compare with the cloud's CPU numbers, run the GPU models on `cpu_small` too:

   ```
   python scripts/bench_run.py --suite cpu_small --device cuda --method ar:runs/flow_v2 --method ar:runs/ar_hist_v2_gpu --method kymo:runs/kymo_v2_gpu
   ```

The comparison is written to `results/bench/<suite>/report.md` and `summary.json`. For the review
page:

```
python scripts/export_bench_review.py --suite full --runs runs/kymo_v2_gpu runs/ar_hist_v2_gpu runs/flow_v2 --out bench_review_full.json
```

### Watching the whole-trajectory model denoise

A video of noise turning into predicted futures (needs `ffmpeg` on the PATH), and the data for
the "From noise to prediction" tab of the review page:

```
python scripts/render_denoising_video.py --model runs/kymo_v2_gpu --suite full --cases c00 c04 c02 --out outputs/denoising_gpu.mp4
python scripts/export_denoising.py --model runs/kymo_v2_gpu --suite full --cases c00 c04 c02 --out denoising_gpu.json
```

Pick cases from `data/bench/full/manifest.json`. At 512 bins × 32 frames the JSON is about
8 times larger than the CPU one, so export fewer states with `--every 4`.

### Testing a variant of the whole-trajectory model

Train the variant with `--seed 0` and `--seed 1`, and the plain model with `--seed 1` as well
(`kymo_v2_gpu` is seed 0). Then compare each variant with the plain model of the same seed
(`bench_compare.py`). Two training seeds of the plain model differ far more than two sampling
seeds, so one trained model per variant is not enough. The attention test in
[`benchmark_results.md`](benchmark_results.md) lists the commands as run.

## Tips for remote desktop

- **Keep runs alive:** close the remote-desktop window (disconnect) instead of signing out.
  Processes keep running after a disconnect, but not after a sign-out. Check that the machine
  will not sleep or restart for updates during a long run.
- **Keep a log:** in PowerShell, `... 2>&1 | Tee-Object -FilePath runs\flow_v2.log` writes
  the output to a file and shows it at the same time.
- **WSL2 also works:** Ubuntu inside WSL2 with the NVIDIA driver installed on Windows runs
  the Linux commands from the README unchanged.
