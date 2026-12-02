#!/usr/bin/env python
"""Calibration: model ensembles vs. repeated simulations from the same state.

For held-out colonies of a lattice dataset:

1. re-run the colony (same seed) to ``--start`` steps,
2. continue it ``--members`` times with fresh random generators under a common
   treatment plan (full treatment from ``--treat-from``) -> true fate distribution,
3. sample ``--members`` futures from the flow model starting at the same ring,
4. the same for the boundary random-walk baseline (fitted on the training colonies),
5. compare: resistant fraction, sector count, radius, roughness and bulge over time,
   takeover time, survival probability of each sector present at the start, and
   rank histograms of simulated outcomes within the model ensemble.

Colonies are chosen among the validation split where the outcome is still open at
the start: some resistant cells at the front (2-60 %) in at least two sectors.

    python scripts/calibrate.py --data data/lattice_v1 --model runs/flow_v1 --colonies 6 --members 32
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from refm.data import RingTrajectory, load_rings, save_rings
from refm.sim.lattice import LatticeColony
from refm.rings import extract_ring
from refm import stats
from refm.baselines import fit_boundary_walk, rollout_boundary_walk


def _plan(original: list[int], start: int, treat_from: int, num_steps: int) -> list[int]:
    return [original[i] if i <= start else int(i >= treat_from) for i in range(num_steps)]


def _ring(col: LatticeColony, n_bins: int, fold_depth: float):
    return extract_ring(col.colony, col.center, n_bins, band_depth=3.0, min_gap=2.0, fold_depth=fold_depth)


def _simulate(job):
    """Recreate the colony up to `start`, then continue with replicate seed `rep_seed`."""
    params, seed, start, plan, t_end, dt, n_bins, fold_depth, rep_seed = job
    col = LatticeColony.new(params, seed)
    start_rings = []
    while col.step <= start:  # ring at step s is taken after running step s
        col.run_step()
        if col.step - 1 in (start - 2, start) and rep_seed is None:
            start_rings.append(_ring(col, n_bins, fold_depth))
    if rep_seed is None:
        return start_rings
    rep = col.restart(rep_seed, treatment_plan=plan)
    rings, times = [_ring(rep, n_bins, fold_depth)], [start]
    while rep.step <= t_end:
        rep.run_step()
        if (rep.step - 1 - start) % dt == 0:
            rings.append(_ring(rep, n_bins, fold_depth))
            times.append(rep.step - 1)
    plan_arr = np.asarray(plan)
    return RingTrajectory(
        fraction=np.stack([r.fraction for r in rings]), radius=np.stack([r.radius for r in rings]),
        n_crossings=np.stack([r.n_crossings for r in rings]), time=np.asarray(times, float),
        treatment_on=plan_arr[np.clip(np.asarray(times), 0, len(plan) - 1)].astype(bool),
        meta={"source": "lattice replicate", "seed": seed, "replicate_seed": rep_seed, "treatment_plan": plan},
    )


def compare(sim: list[RingTrajectory], model: list[RingTrajectory]) -> dict:
    """Distribution distances and calibration of summary statistics between two ensembles."""
    s_sum = [stats.summarize(t) for t in sim]
    m_sum = [stats.summarize(t) for t in model]
    out = {"time": sim[0].time.tolist()}
    for key in ("resistant_fraction", "sector_count", "mean_radius", "roughness", "bulge"):
        S = np.stack([getattr(s, key) for s in s_sum]).astype(float)
        M = np.stack([getattr(s, key) for s in m_sum]).astype(float)
        out[key] = {
            "sim_mean": S.mean(0).tolist(), "sim_q10": np.quantile(S, 0.1, 0).tolist(),
            "sim_q90": np.quantile(S, 0.9, 0).tolist(), "model_mean": M.mean(0).tolist(),
            "model_q10": np.quantile(M, 0.1, 0).tolist(), "model_q90": np.quantile(M, 0.9, 0).tolist(),
            "w1": [stats.wasserstein1(S[:, k], M[:, k]) for k in range(S.shape[1])],
            "sim_spread": [stats.wasserstein1(S[: len(S) // 2, k], S[len(S) // 2:, k]) for k in range(S.shape[1])],
            # rank of every simulated outcome within the model ensemble, at the last time
            "ranks_last": stats.rank_histogram(S[:, -1], [M[:, -1]] * len(S)).tolist(),
            "coverage80_last": stats.interval_coverage(S[:, -1], [M[:, -1]] * len(S), 0.8),
        }
    s_take = [s.takeover_time for s in s_sum]
    m_take = [s.takeover_time for s in m_sum]
    out["takeover"] = {"sim": s_take, "model": m_take, "w1": stats.wasserstein1(s_take, m_take),
                       "sim_never": float(np.mean(np.isnan(s_take))), "model_never": float(np.mean(np.isnan(m_take)))}
    # survival probability of each sector present at the start (same start ring for all members)
    s_alive = np.stack([stats.sector_survival(t)[-1] for t in sim]).mean(0)
    m_alive = np.stack([stats.sector_survival(t)[-1] for t in model]).mean(0)
    out["sector_survival"] = {"sim": s_alive.tolist(), "model": m_alive.tolist(),
                              "brier": float(np.mean((s_alive - m_alive) ** 2)) if s_alive.size else np.nan}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--colonies", type=int, default=6)
    ap.add_argument("--members", type=int, default=32)
    ap.add_argument("--start", type=int, default=60)
    ap.add_argument("--treat-from", type=int, default=80)
    ap.add_argument("--t-end", type=int, default=160)
    ap.add_argument("--dt", type=int, default=4)
    ap.add_argument("--euler-steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-bins-sim", type=int, default=2048)
    ap.add_argument("--fold-depth", type=float, default=64.0)
    ap.add_argument("--project", type=float, default=None, help="sector projection threshold (default: off)")
    ap.add_argument("--reuse-sims", action="store_true", help="reuse saved simulator ensembles in --out")
    ap.add_argument("--device", default="auto", help="auto (CUDA if available), cuda or cpu, for the model")
    args = ap.parse_args()

    import torch

    from refm.ml.flow import load_model, rollout_ensemble

    out = Path(args.out or Path(args.model) / "calibration")
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    full = data / "rings_full.h5"
    files = [full] if full.exists() else sorted((data / "shards").glob("colony_*.h5"))
    trajs = [t for f in files for t in load_rings(f)[0]]
    model, cfg = load_model(args.model, device=args.device)
    valid = []
    for t in trajs:
        if t.meta.get("split") != "valid":
            continue
        k = int(np.argmin(np.abs(t.time - args.start)))
        f = t.pool(cfg.n_bins).fraction[k]
        if 0.02 <= np.nanmean(f) <= 0.6 and stats.sector_count(f) >= 2:
            valid.append(t)
    valid = valid[: args.colonies]
    print(f"{len(valid)} validation colonies with an open outcome at step {args.start}")
    walk = fit_boundary_walk([t.pool(cfg.n_bins) for t in trajs if t.meta.get("split") == "train"])
    print(f"boundary walk baseline: {walk}")
    torch.set_num_threads(args.workers)
    ctx = mp.get_context("spawn")
    results = {}
    t0 = time.time()
    for ci, tr in enumerate(valid):
        params, seed = tr.meta["params"], int(tr.meta["seed"])
        plan = _plan(tr.meta["treatment_plan"], args.start, args.treat_from, int(params["num_steps"]))
        base = (params, seed, args.start, plan, args.t_end, args.dt, args.n_bins_sim, args.fold_depth)
        sim_file = out / f"colony{ci}_sim.h5"
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as ex:
            start_rings = ex.submit(_simulate, base + (None,)).result()
            if args.reuse_sims and sim_file.exists():
                reps = load_rings(sim_file)[0]
            else:
                reps = list(ex.map(_simulate, [base + (10_000 + m,) for m in range(args.members)]))
                save_rings(sim_file, reps, time_unit="step")
        sim = [r.pool(cfg.n_bins) for r in reps]
        prev, cur = (RingTrajectory(fraction=np.stack([r.fraction]), radius=np.stack([r.radius]), time=[0.0],
                                    treatment_on=[False]).pool(cfg.n_bins) for r in start_rings)
        g0 = (cur.radius[0] - prev.radius[0]) / 2.0
        ens = rollout_ensemble(model, cur.fraction[0], cur.radius[0], g0, float(args.start), np.asarray(plan, float),
                               float(args.t_end), args.dt, args.members, n_steps=args.euler_steps, seed=ci,
                               project=args.project)
        save_rings(out / f"colony{ci}_model.h5", ens, time_unit="step")
        base_ens = rollout_boundary_walk(walk, cur.fraction[0], cur.radius[0], g0, float(args.start),
                                         np.asarray(plan, float), float(args.t_end), args.dt, args.members, seed=ci)
        save_rings(out / f"colony{ci}_baseline.h5", base_ens, time_unit="step")
        res = compare(sim, ens)
        res["baseline"] = compare(sim, base_ens)
        res["colony"] = {"seed": seed, "attrs": tr.meta["attrs"], "start": args.start, "treat_from": args.treat_from,
                         "g0": np.round(g0, 3).tolist()}
        res["baseline_params"] = walk.to_dict()
        res["settings"] = {"dt": args.dt, "euler_steps": args.euler_steps, "project": args.project,
                           "members": args.members}
        results[f"colony{ci}"] = res
        r = res["resistant_fraction"]
        b = res["baseline"]
        print(f"colony {ci}: R at end sim {r['sim_mean'][-1]:.2f} model {r['model_mean'][-1]:.2f} "
              f"baseline {b['resistant_fraction']['model_mean'][-1]:.2f}; W1(R) model {r['w1'][-1]:.3f} "
              f"baseline {b['resistant_fraction']['w1'][-1]:.3f}; survival Brier model "
              f"{res['sector_survival']['brier']:.3f} baseline {b['sector_survival']['brier']:.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        (out / "calibration.json").write_text(json.dumps(results, default=float))
    print(f"wrote {out / 'calibration.json'}")


if __name__ == "__main__":
    main()
