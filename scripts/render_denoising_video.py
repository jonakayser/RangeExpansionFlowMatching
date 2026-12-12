#!/usr/bin/env python
"""Render an explainer video of the whole-trajectory model turning noise into futures.

For each chosen benchmark case, on a black background: the flow from pure noise (t = 0) to the
sampled future (t = 1). The first prediction is shown as a colony and, next to it, as a
kymograph (angle across, future step down); both evolve together. Three more predictions from
other noise draws and one restart of the simulator are shown for comparison. Sensitive (wild
type) cells are royal blue, resistant (mutant) cells goldenrod.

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

from refm.viz_denoise import RES, SENS, colony_image, denoising_path, kymo_image

BG, INK, MUTED, RULE = "#000000", "#f2f4f6", "#9aa6b1", "#3a424a"


def describe(case: dict) -> str:
    s = case["fitness"]
    adv = "resistance is an advantage" if s < 0 else "resistance has a cost"
    treat = "never treated" if case["onset"] is None else f"treated from step {case['onset']}"
    return f"Test colony {case['case_id']}:  pS/pR − 1 = {s:+.3f} ({adv}), {treat}"


def lerp(a, b, w):
    return a * (1 - w) + b * w


def frame_box(ax, color=RULE, lw=1.0):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(color), s.set_linewidth(lw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/kymo_v2")
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--cases", nargs="+", default=["c00", "c04", "c02"])
    ap.add_argument("--steps", type=int, default=60, help="Euler steps of the flow")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--sub", type=int, default=3, help="video frames per Euler step")
    ap.add_argument("--hold-start", type=float, default=1.5)
    ap.add_argument("--hold-end", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--label", default=None, help="model description in the subtitle")
    ap.add_argument("--still", type=float, default=None,
                    help="only save one frame of the first case at this flow time (0 to 1), as a PNG at --out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from refm.ml.kymo import load_kymo

    torch.set_num_threads(4)
    model, cfg = load_kymo(args.model)
    label = args.label or f"{Path(args.model).name}: {cfg.n_bins} bins, {cfg.frames} future frames of {cfg.dt} steps"
    suite_dir = Path(args.bench_dir) / args.suite
    cases = {c["case_id"]: c for c in json.loads((suite_dir / "manifest.json").read_text())["suite"]["cases"]}

    tmp = Path(tempfile.mkdtemp())
    n = 0
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    size = 820
    for cid in args.cases:
        p = denoising_path(model, cfg, suite_dir, cases[cid], members=4, n_steps=args.steps, seed=args.seed)
        H, T = p.history, p.truth
        r_max = max(p.radius[-1].max(), T.radius.max()) * 1.04
        r_start = float(H.radius[-1].mean())
        past_f, past_r = H.fraction[::2], H.radius[::2]
        truth_img = colony_image(past_f, past_r, T.fraction[1:], T.radius[1:], 300, r_max)
        truth_ky = kymo_image(T.fraction[1:])
        t_first, t_last = int(p.times[0]), int(p.times[-1])
        S = len(p.flow_t)
        sched = [0.0] * int(args.hold_start * args.fps)
        sched += list(np.linspace(0, S - 1, (S - 1) * args.sub + 1))
        sched += [S - 1.0] * int(args.hold_end * args.fps)
        if args.still is not None:
            sched = [args.still * (S - 1)]
        for pos in sched:
            i = int(np.floor(pos))
            j, w = min(i + 1, S - 1), pos - i
            f = lerp(p.fraction[i], p.fraction[j], w)
            r = lerp(p.radius[i], p.radius[j], w)
            t = lerp(p.flow_t[i], p.flow_t[j], w)
            fig.clf()
            fig.text(0.025, 0.935, "From noise to a future colony", color=INK, fontsize=30, weight="bold")
            fig.text(0.025, 0.893, describe(p.case), color=MUTED, fontsize=15)
            fig.text(0.025, 0.862, f"Whole-trajectory flow model ({label}): the colony's whole future, "
                     f"steps {t_first}–{t_last}, in one sample", color=MUTED, fontsize=13)
            # colony of prediction 1
            ax = fig.add_axes([0.015, 0.07, 0.42, 0.75])
            ax.imshow(colony_image(past_f, past_r, f[0], r[0], size, r_max), interpolation="nearest")
            c = (size - 1) / 2
            th = np.linspace(0, 2 * np.pi, 400)
            rp = r_start / r_max * c
            ax.plot(c + rp * np.cos(th), c + rp * np.sin(th), color="white", lw=1.2, ls=(0, (4, 4)), alpha=0.8)
            ax.set_axis_off()
            ax.set_title("Prediction 1 as a colony", color=INK, fontsize=16, loc="left", pad=6)
            # the same prediction as a kymograph
            axk = fig.add_axes([0.465, 0.37, 0.305, 0.45])
            axk.imshow(kymo_image(f[0]), aspect="auto", interpolation="nearest",
                       extent=[0, 360, t_last + cfg.dt / 2, t_first - cfg.dt / 2])
            axk.set_title("The same prediction as a kymograph", color=INK, fontsize=16, loc="left", pad=6)
            axk.tick_params(colors=MUTED, labelsize=11, length=3)
            axk.set_xticks([0, 90, 180, 270, 360])
            axk.set_xlabel("angle (degrees)", color=MUTED, fontsize=12)
            axk.set_ylabel("step", color=MUTED, fontsize=12)
            for s in axk.spines.values():
                s.set_color(RULE)
            # three more predictions
            for m in range(1, 4):
                axm = fig.add_axes([0.465 + (m - 1) * 0.104, 0.075, 0.097, 0.19])
                axm.imshow(kymo_image(f[m]), aspect="auto", interpolation="nearest")
                frame_box(axm)
                axm.set_title(f"Prediction {m + 1}", color=MUTED, fontsize=12, loc="left", pad=4)
            fig.text(0.465, 0.29, "Other noise draws, same colony", color=INK, fontsize=13)
            # simulator for comparison
            fig.text(0.805, 0.795, "Your simulator, one restart", color=INK, fontsize=14)
            axt = fig.add_axes([0.805, 0.57, 0.175, 0.21])
            axt.imshow(truth_ky, aspect="auto", interpolation="nearest")
            frame_box(axt)
            axc = fig.add_axes([0.845, 0.355, 0.095, 0.17])
            axc.imshow(truth_img, interpolation="nearest")
            axc.set_axis_off()
            # flow-time bar
            fig.text(0.805, 0.215, f"flow time  t = {t:.2f}", color=INK, fontsize=22, weight="bold")
            axb = fig.add_axes([0.805, 0.165, 0.175, 0.03])
            axb.barh([0], [t], color=RES, height=1)
            axb.barh([0], [1 - t], left=[t], color="#1e2328", height=1)
            axb.set_xlim(0, 1), axb.set_axis_off()
            fig.text(0.805, 0.13, "t = 0: pure noise", color=MUTED, fontsize=12)
            fig.text(0.98, 0.13, "t = 1: prediction", color=MUTED, fontsize=12, ha="right")
            # legend
            for k, (col, name) in enumerate([(SENS, "sensitive (wild type)"), (RES, "resistant (mutant)")]):
                y0 = 0.075 - k * 0.032
                fig.patches.append(plt.Rectangle((0.805, y0), 0.009, 0.016, transform=fig.transFigure, color=col))
                fig.text(0.818, y0, name, color=MUTED, fontsize=12)
            fig.text(0.805, 0.012, "dashed circle: front when the prediction starts", color=MUTED, fontsize=11)
            if args.still is not None:
                fig.savefig(args.out, facecolor=BG)
                print(f"wrote {args.out}")
                return
            fig.savefig(tmp / f"f{n:05d}.png", facecolor=BG)
            n += 1
        print(f"{cid}: {len(sched)} frames", flush=True)
    plt.close(fig)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "f%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", args.out]
    subprocess.run(cmd, check=True)
    print(f"wrote {args.out} ({n} frames, {n / args.fps:.1f} s)")


if __name__ == "__main__":
    main()
