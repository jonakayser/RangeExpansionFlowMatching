#!/usr/bin/env python
"""Convert a spatial_prediction HDF5 file (Eden sim, streaksim export or yeast data) to a ring dataset.

    python scripts/convert_spatial_prediction.py --in colony.hdf5 --out data/colony_rings.h5
"""

from __future__ import annotations

import argparse
import time

from refm.data import save_rings
from refm.data.spatial_prediction import describe, load_spatial_prediction


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bins", type=int, default=None, help="default: ~1 bin per pixel at the image edge")
    ap.add_argument("--cells-per-px", type=float, default=16.0, help="simulation upscale_factor")
    ap.add_argument("--band-depth-px", type=float, default=3.0)
    ap.add_argument("--min-gap-px", type=float, default=2.0)
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--time-unit", default="step")
    args = ap.parse_args()

    print(describe(args.inp))
    t0 = time.time()
    trajs = load_spatial_prediction(
        args.inp, args.n_bins, cells_per_px=args.cells_per_px, band_depth_px=args.band_depth_px,
        min_gap_px=args.min_gap_px, splits=tuple(args.splits), limit=args.limit,
    )
    save_rings(args.out, trajs, attrs={"converted_from": args.inp, "args": vars(args)}, time_unit=args.time_unit)
    print(f"wrote {len(trajs)} trajectories x {trajs[0].n_bins} bins to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
