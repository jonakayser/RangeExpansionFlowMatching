#!/usr/bin/env python
"""Export one real training example and the trained model's flow on it, for the explainer page.

Picks a validation colony with several resistant sectors, re-simulates it with the lattice
port to get the 256-px images, and records for the pair (step t0 -> t0 + dt):
the images and rings, the encoded model inputs and target, a straight-line interpolation
from noise with the model's velocity at several flow times, and Euler sampling from noise.

    python scripts/export_model_explainer.py --data data/lattice_v1 --model runs/flow_v1 --out explainer.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from refm import stats
from refm.data import load_rings
from refm.ml.data import Encoding, interval_treatment, treatment_plan_of
from refm.ml.flow import load_model
from refm.sim.lattice import LatticeColony


def r3(a):
    return np.round(np.asarray(a, dtype=float), 3).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=int, default=40)
    ap.add_argument("--dt", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, cfg = load_model(args.model)
    enc = Encoding()
    N = cfg.n_bins

    trajs, _ = load_rings(Path(args.data) / "rings_full.h5")
    pick = None
    for idx, tr in enumerate(trajs):
        if tr.meta["split"] != "valid":
            continue
        p = tr.pool(N)
        k = int(np.argmin(np.abs(p.time - args.t0)))
        f = p.fraction[k]
        if 6 <= stats.sector_count(f) <= 14 and 0.2 <= f.mean() <= 0.6 and not p.treatment_on[k]:
            pick = (idx, tr, p, k)
            break
    idx, tr, p, k = pick
    m = args.dt // int(p.time[1] - p.time[0])
    t0, t1 = int(p.time[k]), int(p.time[k + m])
    g_prev = (p.radius[k] - p.radius[k - 1]) / float(p.time[k] - p.time[k - 1])
    plan = treatment_plan_of(tr)
    share, now, tau = interval_treatment(plan, t0, args.dt)
    cond = enc.encode_state(p.fraction[k], p.radius[k], g_prev)
    x1 = enc.encode_target(p.fraction[k + m], p.radius[k + m], p.radius[k], float(args.dt))
    glob = enc.encode_globals(float(args.dt), share, now, tau, float(p.radius[k].mean()))

    # images at t0 and t1 from the lattice port (same seed and parameters as the dataset run)
    col = LatticeColony.new(tr.meta["params"], int(tr.meta["seed"]))
    images = {}
    while col.step <= t1:
        col.run_step()
        if col.step - 1 in (t0, t1):
            images[col.step - 1] = col.frame().astype(np.uint8)
    s = int(col.params["upscale_factor"])
    center_px = ((col.center + 0.5) / s - 0.5).tolist()

    # straight-line interpolation from one noise draw, with the model's velocity along it
    gen = torch.Generator().manual_seed(args.seed)
    x0 = torch.randn((1, 2, N), generator=gen)
    x1_t = torch.from_numpy(x1)[None]
    c_t, g_t = torch.from_numpy(cond)[None], torch.from_numpy(glob)[None]
    ts = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
    xt_list, v_list, err = [], [], []
    with torch.no_grad():
        for t in ts:
            xt = (1 - t) * x0 + t * x1_t
            v = model(xt, torch.tensor([t]), c_t, g_t)
            xt_list.append(r3(xt[0]))
            v_list.append(r3(v[0]))
            err.append(float(torch.mean((v - (x1_t - x0)) ** 2)))
        # Euler sampling from the same noise, and from other noise draws
        steps = 20
        x = x0.clone()
        traj = [r3(x[0])]
        for i in range(steps):
            t = i / steps
            x = x + model(x, torch.tensor([t]), c_t, g_t) / steps
            traj.append(r3(x[0]))
        extra = torch.randn((8, 2, N), generator=gen)
        xe = extra.clone()
        for i in range(steps):
            xe = xe + model(xe, torch.full((8,), i / steps), c_t.expand(8, -1, -1), g_t.expand(8, -1)) / steps
    f_s, r_s, _ = enc.decode_target(x.numpy(), p.radius[k][None], float(args.dt))
    f_e, r_e, _ = enc.decode_target(xe.numpy(), np.repeat(p.radius[k][None], 8, 0), float(args.dt))

    a = tr.meta["attrs"]
    n_par = {name: sum(q.numel() for q in mod.parameters()) for name, mod in
             [("embedding", model.emb), ("input", model.inp), ("encoder", model.down), ("downsampling", model.pool),
              ("bottleneck", model.mid), ("decoder", model.up), ("output", model.out)]}
    out = {
        "colony": {"index": idx, "seed": int(tr.meta["seed"]), "split": tr.meta["split"],
                   "fitness": a["proliferation_difference"], "mixing": a["colony_mixing_ratio"],
                   "p_s": a["proliferation_rate_sensitive"], "p_r": a["proliferation_rate_resistant"]},
        "pair": {"t0": t0, "t1": t1, "dt": args.dt, "glob": r3(glob),
                 "glob_names": ["Δt / 8", "treated share of the interval", "treated now", "steps since onset / 100",
                                "mean radius / 2000"]},
        "images": {"size": int(images[t0].shape[0]), "cells_per_px": s, "center_px": center_px,
                   "t0": base64.b64encode(images[t0].tobytes()).decode(),
                   "t1": base64.b64encode(images[t1].tobytes()).decode()},
        "rings": {"N": N, "f0": r3(p.fraction[k]), "r0": r3(p.radius[k]), "f1": r3(p.fraction[k + m]),
                  "r1": r3(p.radius[k + m]), "g_prev": r3(g_prev), "n_bins_full": tr.n_bins},
        "enc": {"cond": r3(cond), "x1": r3(x1), "growth_scale": enc.growth_scale, "shape_scale": enc.shape_scale},
        "flow": {"x0": r3(x0[0]), "ts": ts, "xt": xt_list, "v": v_list, "u": r3((x1_t - x0)[0]), "mse": err},
        "sample": {"steps": steps, "traj": traj, "f": r3(f_s[0]), "r": r3(r_s[0]),
                   "extra_f": [r3(f) for f in f_e], "extra_r": [r3(r) for r in r_e],
                   "extra_sectors": [stats.sector_count(f) for f in f_e],
                   "true_sectors": stats.sector_count(p.fraction[k + m])},
        "arch": {"width": cfg.width, "mults": list(cfg.mults), "params": n_par,
                 "total": sum(q.numel() for q in model.parameters())},
        "training": json.loads((Path(args.model) / "config.json").read_text()),
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"colony {out['colony']['index']} (seed {out['colony']['seed']}), pair {t0}->{t1}; "
          f"velocity MSE along the path {np.round(err, 3).tolist()}; sectors true {out['sample']['true_sectors']} "
          f"sampled {out['sample']['extra_sectors']}; wrote {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
