#!/usr/bin/env python
"""Generate a ring dataset from the minimal Eden model.

Example (small smoke-test dataset)::

    python scripts/generate_eden_rings.py --out data/eden_small.h5 \
        --n-traj 16 --r-max 300 --t-end 240 --dt-frame 4 \
        --p-resistant 0.05 0.15 --cost 0 0.05 \
        --treated-fraction 0.5 --t-treatment 80 160 --workers 4
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from refm.data import save_rings
from refm.rings import n_bins_for_radius
from refm.sim import EdenParams, generate_eden_dataset, sample_eden_params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-traj", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--r0", type=float, default=20.0, help="inoculum radius (cell widths)")
    ap.add_argument("--r-max", type=float, default=300.0, help="lattice radius (cell widths)")
    ap.add_argument("--n-bins", type=int, default=None, help="default: ~1 cell per bin at r-max")
    ap.add_argument("--t-end", type=float, default=200.0)
    ap.add_argument("--dt-frame", type=float, default=4.0)
    ap.add_argument("--p-resistant", type=float, nargs="+", default=[0.05], help="value or range lo hi")
    ap.add_argument("--cost", type=float, nargs="+", default=[0.02], help="value or range lo hi")
    ap.add_argument("--treated-fraction", type=float, default=0.5)
    ap.add_argument("--t-treatment", type=float, nargs="+", default=[100.0], help="value or range lo hi")
    ap.add_argument("--rate-sensitive-treated", type=float, default=0.0)
    ap.add_argument("--neighborhood", type=int, default=4, choices=(4, 8))
    ap.add_argument("--band-depth", type=float, default=3.0)
    ap.add_argument("--min-gap", type=float, default=2.0)
    args = ap.parse_args()

    def as_range(v):
        return (v[0], v[0]) if len(v) == 1 else (v[0], v[1])

    base = EdenParams(
        r0=args.r0,
        r_max=args.r_max,
        rate_sensitive_treated=args.rate_sensitive_treated,
        neighborhood=args.neighborhood,
    )
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    params = sample_eden_params(
        args.n_traj, base, rng,
        p_resistant=as_range(args.p_resistant),
        cost=as_range(args.cost),
        treated_fraction=args.treated_fraction,
        t_treatment=as_range(args.t_treatment),
    )
    n_bins = args.n_bins or n_bins_for_radius(args.r_max)
    frame_times = np.arange(0.0, args.t_end + 1e-9, args.dt_frame)
    extract_kwargs = dict(band_depth=args.band_depth, min_gap=args.min_gap)

    t0 = time.time()
    trajs = generate_eden_dataset(
        params, frame_times, n_bins, seed=args.seed, workers=args.workers, extract_kwargs=extract_kwargs
    )
    lengths = [t.n_frames for t in trajs]
    save_rings(args.out, trajs, attrs={"generator": "scripts/generate_eden_rings.py", "args": vars(args)})
    print(
        f"wrote {len(trajs)} trajectories x {n_bins} bins to {args.out} in {time.time() - t0:.1f}s; "
        f"frames per trajectory: min {min(lengths)}, max {max(lengths)} (of {len(frame_times)})"
    )
    if min(lengths) < len(frame_times):
        print("note: some runs hit r-max early; raise --r-max or lower --t-end for full-length trajectories")


if __name__ == "__main__":
    main()
