#!/usr/bin/env python
"""Run one treated Eden colony and plot lattice snapshots, extracted fronts and kymographs.

    python scripts/plot_eden_example.py --out outputs/eden_example.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from refm.rings import n_bins_for_radius
from refm.sim import EdenParams, simulate_eden_rings

COLORS = ListedColormap(["#ffffff", "#7a8fa6", "#d1495b"])  # empty, sensitive, resistant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/eden_example.png")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--r-max", type=float, default=300.0)
    ap.add_argument("--t-treatment", type=float, default=110.0)
    ap.add_argument("--t-end", type=float, default=200.0)
    ap.add_argument("--p-resistant", type=float, default=0.1)
    ap.add_argument("--cost", type=float, default=0.02)
    args = ap.parse_args()

    p = EdenParams(
        r0=20, p_resistant=args.p_resistant, rate_resistant=1 - args.cost,
        t_treatment=args.t_treatment, r_max=args.r_max,
    )
    n_bins = n_bins_for_radius(args.r_max)
    times = np.arange(0, args.t_end + 1e-9, 2.0)
    tr, frames = simulate_eden_rings(p, times, n_bins, seed=args.seed, keep_frames=True)
    T = tr.n_frames
    i_treat = int(np.argmax(tr.treatment_on)) if tr.treatment_on.any() else T - 1
    show = [i_treat, T - 1]

    fig = plt.figure(figsize=(13, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    th = 2 * np.pi * (np.arange(n_bins) + 0.5) / n_bins
    cy, cx = tr.center
    for col, i in enumerate(show):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[i], cmap=COLORS, vmin=0, vmax=2, interpolation="nearest")
        r = tr.radius[i]
        ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color="k", lw=0.6)
        folded = tr.n_crossings[i] > 1
        ax.plot((cx + r * np.cos(th))[folded], (cy + r * np.sin(th))[folded], ".", color="orange", ms=2)
        ax.set_title(f"t = {tr.time[i]:g}" + (" (treatment starts)" if i == i_treat else ""))
        ax.set_axis_off()

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(tr.time, np.nanmean(tr.fraction, 1), label="mean resistant fraction at front")
    ax.plot(tr.time, tr.fold_fraction, label="fraction of folded bins")
    ax2 = ax.twinx()
    ax2.plot(tr.time, tr.radius.mean(1), "k--", lw=1, label="mean radius")
    ax2.plot(tr.time, tr.radius.max(1), "k:", lw=1, label="max radius")
    ax2.set_ylabel("radius (cells)")
    if tr.treatment_on.any():
        ax.axvline(args.t_treatment, color="grey", lw=0.8)
    ax.set_xlabel("time")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    extent = [0, 360, tr.time[-1], tr.time[0]]
    ax = fig.add_subplot(gs[1, :2])
    im = ax.imshow(tr.fraction, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    ax.set_xlabel("angle (deg)")
    ax.set_ylabel("time")
    ax.set_title(f"resistant fraction f(theta, t), {n_bins} bins")
    fig.colorbar(im, ax=ax)

    ax = fig.add_subplot(gs[1, 2])
    dr = tr.radius - tr.radius.mean(1, keepdims=True)
    lim = np.nanpercentile(np.abs(dr), 99)
    im = ax.imshow(dr, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=extent, interpolation="nearest")
    ax.set_xlabel("angle (deg)")
    ax.set_title("r(theta, t) - mean r(t)")
    fig.colorbar(im, ax=ax)

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
