#!/usr/bin/env python
"""Re-run model rollouts with other settings against saved calibration simulations.

    python scripts/ablate_rollout.py --model runs/flow_v1 --dt 2 4 8 --project 0.25 none
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from refm import stats
from refm.data import load_rings
from refm.ml.flow import load_model, rollout_ensemble


def growth_before(colony: dict, n_bins: int, data: str = "data/lattice_v1") -> np.ndarray:
    """Growth per step over the two steps before the start, from the stored dataset ring (no future info)."""
    trajs, _ = load_rings(Path(data) / "rings_full.h5")
    tr = next(t for t in trajs if int(t.meta["seed"]) == int(colony["seed"])).pool(n_bins)
    k = int(np.argmin(np.abs(tr.time - colony["start"])))
    return (tr.radius[k] - tr.radius[k - 1]) / float(tr.time[k] - tr.time[k - 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--dt", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--project", nargs="+", default=["0.25"])
    ap.add_argument("--euler-steps", type=int, nargs="+", default=[20])
    ap.add_argument("--members", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto (CUDA if available), cuda or cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cal_dir = Path(args.calibration or Path(args.model) / "calibration")
    cal = json.loads((cal_dir / "calibration.json").read_text())
    model, cfg = load_model(args.model, device=args.device)
    results = []
    for key, res in cal.items():
        sims, _ = load_rings(cal_dir / f"{key}_sim.h5")
        sims = [s.pool(cfg.n_bins) for s in sims]
        t_check = [res["colony"]["treat_from"], res["colony"]["treat_from"] + 20]
        s0 = sims[0]
        plan = np.asarray(sims[0].meta["treatment_plan"], float)
        g0 = np.asarray(res["colony"]["g0"]) if "g0" in res["colony"] else growth_before(res["colony"], cfg.n_bins)
        sim_take = [stats.takeover_time(s) for s in sims]
        sim_sec = {t: [stats.sector_count(s.fraction[int(np.argmin(np.abs(s.time - t)))]) for s in sims] for t in t_check}
        for dt, proj, ne in itertools.product(args.dt, args.project, args.euler_steps):
            p = None if proj == "none" else float(proj)
            ens = rollout_ensemble(model, s0.fraction[0], s0.radius[0], g0,
                                   float(s0.time[0]), plan, float(s0.time[-1]), dt, args.members,
                                   n_steps=ne, project=p, seed=1)
            take = [stats.takeover_time(e) for e in ens]
            row = {"colony": key, "dt": dt, "project": proj, "euler": ne,
                   "takeover_sim": float(np.nanmean(sim_take)), "takeover_model": float(np.nanmean(take)),
                   "takeover_w1": stats.wasserstein1(sim_take, take)}
            for t in t_check:
                ms = [stats.sector_count(e.fraction[int(np.argmin(np.abs(e.time - t)))]) for e in ens]
                row[f"sectors@{t}"] = [float(np.mean(sim_sec[t])), float(np.mean(ms))]
            r_sim = np.mean([s.radius[-1].mean() for s in sims])
            row["radius_end_rel_err"] = float(np.mean([e.radius[-1].mean() for e in ens]) / r_sim - 1)
            results.append(row)
            print(json.dumps(row), flush=True)
    (cal_dir / "ablation.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
