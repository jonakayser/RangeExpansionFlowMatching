#!/usr/bin/env python
"""Export the whole-trajectory model's denoising path for the interactive review page.

    python scripts/export_denoising.py --model runs/kymo_v2 --cases c00 c04 c02 --out denoising.json

Per case: the colony's past rings, one simulator restart, and for 4 samples the decoded
state at every ``--every``-th Euler step (resistant fraction as uint8 x 250, radius as
uint16 x 10, both base64).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from refm.viz_denoise import denoising_path


def b64(a, dtype, scale):
    a = np.nan_to_num(np.asarray(a, float)) * scale
    info = np.iinfo(dtype)
    return base64.b64encode(np.clip(np.round(a), info.min, info.max).astype(np.dtype(dtype).newbyteorder("<")).tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/kymo_v2")
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--cases", nargs="+", default=["c00", "c04", "c02"])
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from refm.ml.kymo import load_kymo

    torch.set_num_threads(4)
    model, cfg = load_kymo(args.model)
    suite_dir = Path(args.bench_dir) / args.suite
    cases = {c["case_id"]: c for c in json.loads((suite_dir / "manifest.json").read_text())["suite"]["cases"]}
    out = {"model": Path(args.model).name, "n_bins": cfg.n_bins, "frames": cfg.frames, "dt": cfg.dt,
           "euler_steps": args.steps, "members": args.members, "cases": []}
    for cid in args.cases:
        p = denoising_path(model, cfg, suite_dir, cases[cid], members=args.members, n_steps=args.steps, seed=args.seed)
        keep = np.arange(0, len(p.flow_t), args.every)
        if keep[-1] != len(p.flow_t) - 1:
            keep = np.r_[keep, len(p.flow_t) - 1]
        H, T = p.history, p.truth
        out["cases"].append({
            "case": p.case, "flow_t": p.flow_t[keep].round(4).tolist(), "times": p.times.tolist(),
            "S": len(keep), "M": args.members, "F": p.fraction.shape[2], "N": cfg.n_bins,
            "frac": b64(p.fraction[keep], np.uint8, 250), "rad": b64(p.radius[keep], np.uint16, 10),
            "hist_t": H.time.tolist(), "hist_f": b64(H.fraction, np.uint8, 250), "hist_r": b64(H.radius, np.uint16, 10),
            "truth_t": T.time.tolist(), "truth_f": b64(T.fraction, np.uint8, 250), "truth_r": b64(T.radius, np.uint16, 10),
            "end_fraction": {"samples": p.fraction[-1][:, -1].mean(-1).round(3).tolist(),
                             "simulator": float(np.mean([s.fraction[-1].mean() for s in p.truth_all]))},
        })
        print(f"{cid}: {len(keep)} states", flush=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
