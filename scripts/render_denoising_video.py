#!/usr/bin/env python
"""Render an explainer video of the whole-trajectory model turning noise into futures.

For each chosen benchmark case: the flow from pure noise (t = 0) to the sampled future
(t = 1), shown as four sampled kymographs, as the colony of the first sample, and next to
one restart of the simulator.

    python scripts/render_denoising_video.py --model runs/kymo_v2 --cases c00 c04 c02 --out denoising.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from refm.viz_denoise import colony_image, denoising_path, kymo_image

INK, MUTED, BG = "#e7ecf0", "#9aa6b1", "#0d1013"


def describe(case: dict) -> str:
    s = case["fitness"]
    adv = "resistance is an advantage" if s < 0 else "resistance has a cost"
    treat = "never treated" if case["onset"] is None else f"treated from step {case['onset']}"
    return f"Test colony {case['case_id']}: pS/pR − 1 = {s:+.3f} ({adv}), {treat}"


def lerp(a, b, w):
    return a * (1 - w) + b * w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/kymo_v2")
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--cases", nargs="+", default=["c00", "c04", "c02"])
    ap.add_argument("--steps", type=int, default=60, help="Euler steps of the flow")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--sub", type=int, default=2, help="video frames per Euler step")
    ap.add_argument("--hold-start", type=float, default=1.5)
    ap.add_argument("--hold-end", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from refm.ml.kymo import load_kymo

    torch.set_num_threads(4)
    model, cfg = load_kymo(args.model)
    suite_dir = Path(args.bench_dir) / args.suite
    cases = {c["case_id"]: c for c in json.loads((suite_dir / "manifest.json").read_text())["suite"]["cases"]}

    tmp = Path(tempfile.mkdtemp())
    n = 0
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    for cid in args.cases:
        p = denoising_path(model, cfg, suite_dir, cases[cid], members=4, n_steps=args.steps, seed=args.seed)
        H, T = p.history, p.truth
        r_max = max(p.radius[-1].max(), T.radius.max()) * 1.04
        truth_img = colony_image(H.fraction[::2], H.radius[::2], T.fraction[1:], T.radius[1:], 360, r_max)
        truth_ky = kymo_image(T.fraction[1:])
        S = len(p.flow_t)
        sched = [0.0] * int(args.hold_start * args.fps)
        sched += list(np.linspace(0, S - 1, (S - 1) * args.sub + 1))
        sched += [S - 1.0] * int(args.hold_end * args.fps)
        for pos in sched:
            i = int(np.floor(pos))
            j, w = min(i + 1, S - 1), pos - i
            f = lerp(p.fraction[i], p.fraction[j], w)
            r = lerp(p.radius[i], p.radius[j], w)
            t = lerp(p.flow_t[i], p.flow_t[j], w)
            fig.clf()
            fig.text(0.03, 0.94, "From noise to a future colony: the whole-trajectory flow model", color=INK,
                     fontsize=19, weight="bold")
            fig.text(0.03, 0.895, describe(p.case) + f" · 128 steps of future predicted in one sample", color=MUTED,
                     fontsize=12)
            ax = fig.add_axes([0.02, 0.10, 0.40, 0.74])
            ax.imshow(colony_image(H.fraction[::2], H.radius[::2], f[0], r[0], 360, r_max))
            ax.set_axis_off()
            ax.set_title("Sample 1 as a colony (past rings + predicted rings)", color=INK, fontsize=12)
            for m in range(4):
                axk = fig.add_axes([0.45 + (m % 2) * 0.27, 0.50 - (m // 2) * 0.27, 0.25, 0.22])
                axk.imshow(kymo_image(f[m]), aspect="auto", interpolation="nearest")
                axk.set_xticks([]), axk.set_yticks([])
                for s in axk.spines.values():
                    s.set_color("#262d34")
                axk.set_title(f"Sample {m + 1}: angle →, future time ↓", color=MUTED, fontsize=10)
            axt = fig.add_axes([0.45, 0.06, 0.16, 0.12])
            axt.imshow(truth_ky, aspect="auto", interpolation="nearest")
            axt.set_xticks([]), axt.set_yticks([])
            axt.set_title("your simulator", color=MUTED, fontsize=10)
            axc = fig.add_axes([0.62, 0.035, 0.09, 0.16])
            axc.imshow(truth_img)
            axc.set_axis_off()
            # flow-time bar
            axb = fig.add_axes([0.75, 0.11, 0.21, 0.035])
            axb.barh([0], [t], color="#ff3fa4", height=1)
            axb.barh([0], [1 - t], left=[t], color="#262d34", height=1)
            axb.set_xlim(0, 1), axb.set_axis_off()
            fig.text(0.75, 0.165, f"flow time t = {t:.2f}", color=INK, fontsize=15, weight="bold")
            fig.text(0.75, 0.065, "t = 0: pure noise      t = 1: prediction", color=MUTED, fontsize=10)
            fig.savefig(tmp / f"f{n:05d}.png", facecolor=BG)
            n += 1
        print(f"{cid}: {len(sched)} frames", flush=True)
    plt.close(fig)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "f%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out]
    subprocess.run(cmd, check=True)
    print(f"wrote {args.out} ({n} frames, {n / args.fps:.1f} s)")


if __name__ == "__main__":
    main()
