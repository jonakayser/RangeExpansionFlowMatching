#!/usr/bin/env python
"""Plot one colony of a spatial_prediction HDF5 file with its extracted rings.

    python scripts/plot_spatial_prediction.py --in colony.hdf5 --index 0 --out outputs/sp_colony.png
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")

from refm.data.spatial_prediction import iter_colonies, labels_from_onehot, load_spatial_prediction
from refm.viz import plot_trajectory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--index", type=int, default=0, help="colony index in file order")
    ap.add_argument("--out", default="outputs/sp_colony.png")
    ap.add_argument("--cells-per-px", type=float, default=16.0)
    args = ap.parse_args()

    trajs = load_spatial_prediction(args.inp, cells_per_px=args.cells_per_px, limit=args.index + 1)
    traj = trajs[args.index]
    for i, (_, g) in enumerate(iter_colonies(args.inp)):
        if i == args.index:
            frames = labels_from_onehot(g["colony"][()])
            break
    a = traj.meta["attrs"]
    title = (f"{traj.meta['group']}: p_S={a.get('proliferation_rate_sensitive', float('nan')):.3f}, "
             f"p_R={a.get('proliferation_rate_resistant', float('nan')):.3f}, "
             f"S fraction={a.get('colony_mixing_ratio', float('nan')):.2f}")
    fig = plot_trajectory(traj, frames, px_per_unit=1 / args.cells_per_px, title=title)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
