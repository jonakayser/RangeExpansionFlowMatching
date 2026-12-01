#!/usr/bin/env python
"""Run one treated Eden colony and plot lattice snapshots, extracted fronts and kymographs.

    python scripts/plot_eden_example.py --out outputs/eden_example.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import numpy as np

from refm.rings import n_bins_for_radius
from refm.sim import EdenParams, simulate_eden_rings
from refm.viz import plot_trajectory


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
    i_treat = int(np.argmax(tr.treatment_on)) if tr.treatment_on.any() else tr.n_frames // 2
    fig = plot_trajectory(tr, frames, show=[i_treat, tr.n_frames - 1],
                          title=f"Eden colony, seed {args.seed}, treatment at t = {args.t_treatment:g}")

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
