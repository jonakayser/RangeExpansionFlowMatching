#!/usr/bin/env python
"""Generate a training dataset with the lattice simulation (port of spatial_prediction's Simulation).

Per colony this produces
* rings from the full-resolution lattice every ``--ring-every`` steps (``--n-bins`` bins),
* the stored 256-px frames, per-step counts and metadata exactly as spatial_prediction
  saves them, so the data can also be used by that project's training code.

Colonies are written as shards (``<out>/shards/colony_XXXXX.h5``) so an interrupted run
resumes where it stopped; ``--combine`` (default on) then writes

* ``<out>/rings_full.h5``  ring dataset (full grid, regular time steps)
* ``<out>/frames_sp.hdf5`` spatial_prediction-format file (train / valid groups)
* ``<out>/rings_256.h5``   rings from the stored frames, i.e. the route real data takes

Parameters follow spatial_prediction's config/simulation.yaml (``--config`` to read one,
``--set key=value`` to override); treatment delays cycle through ``treat_steps``.

    python scripts/generate_lattice_dataset.py --out data/lattice_v1 --n 160 --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

from refm.data import RingTrajectory, load_rings, save_rings
from refm.data.spatial_prediction import load_spatial_prediction
from refm.sim.lattice import DEFAULT_PARAMS, load_config, simulate, write_spatial_prediction

_SP_KEYS = ("treatment_plan", "sizes", "save_steps", "resistant_number", "sensitive_number")
_SP_SCALARS = ("mixing_ratio", "colony_radius", "proliferation_rate_sensitive", "proliferation_rate_resistant")


def _shard_path(out: Path, index: int) -> Path:
    return out / "shards" / f"colony_{index:05d}.h5"


def _run(job) -> str:
    index, params, seed, ring_every, n_bins, fold_depth, split, out = job
    t0 = time.time()
    steps = list(range(0, int(params["num_steps"]), ring_every))
    res = simulate(params, seed, ring_steps=steps, n_bins=n_bins, extract_kwargs={"fold_depth": fold_depth})
    traj = res.full_rings
    traj.meta.update(split=split, index=index, seconds=round(time.time() - t0, 1))
    path = _shard_path(Path(out), index)
    tmp = path.with_suffix(".tmp")
    save_rings(tmp, [traj], time_unit="step")
    with h5py.File(tmp, "a") as f:
        g = f.create_group("sp")
        g.create_dataset("colony", data=res.data["colony"], compression="lzf")
        for k in _SP_KEYS:
            g.create_dataset(k, data=np.asarray(res.data[k]))
        for k in _SP_SCALARS:
            g.attrs[k] = res.data[k]
        g.attrs["random_seed"] = seed
        g.attrs["split"] = split
    os.replace(tmp, path)
    return f"colony {index} ({split}) in {time.time() - t0:.0f}s"


def _read_shard(path: Path):
    trajs, _ = load_rings(path)
    with h5py.File(path, "r") as f:
        g = f["sp"]
        data = {k: g[k][()] for k in _SP_KEYS}
        data["colony"] = g["colony"][()]
        data.update({k: float(g.attrs[k]) for k in _SP_SCALARS})
        data["random_seeds"] = [int(g.attrs["random_seed"])]
        split = str(g.attrs["split"])
    return trajs[0], data, split


def combine(out: Path, params: dict) -> None:
    shards = sorted((out / "shards").glob("colony_*.h5"))
    trajs, train, valid = [], [], []
    for p in shards:
        traj, data, split = _read_shard(p)
        trajs.append(traj)
        (train if split == "train" else valid).append(data)
    save_rings(out / "rings_full.h5", trajs, attrs={"params": params}, time_unit="step")
    write_spatial_prediction(out / "frames_sp.hdf5", train, valid, params=params)
    low = load_spatial_prediction(out / "frames_sp.hdf5", cells_per_px=params["upscale_factor"])
    save_rings(out / "rings_256.h5", low, attrs={"params": params, "converted_from": "frames_sp.hdf5"},
               time_unit="step")
    print(f"combined {len(shards)} colonies ({len(train)} train, {len(valid)} valid) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026, help="colony i gets seed seed * 100000 + i")
    ap.add_argument("--config", default=None, help="spatial_prediction YAML (default: its values built in)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters (JSON values)")
    ap.add_argument("--ring-every", type=int, default=2, help="steps between full-grid rings")
    ap.add_argument("--n-bins", type=int, default=2048)
    ap.add_argument("--fold-depth", type=float, default=64.0, help="cells behind the front searched for folds")
    ap.add_argument("--valid-fraction", type=float, default=0.2)
    ap.add_argument("--no-combine", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    params = load_config(args.config) if args.config else dict(DEFAULT_PARAMS)
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    delays = params.get("treat_steps") or [params["treatment_delay"]]
    n_valid = int(round(args.n * args.valid_fraction))

    jobs = []
    for i in range(args.n):
        if _shard_path(out, i).exists():
            continue
        p = dict(params, treatment_delay=int(delays[i % len(delays)]))
        split = "valid" if i >= args.n - n_valid else "train"
        jobs.append((i, p, args.seed * 100000 + i, args.ring_every, args.n_bins, args.fold_depth, split, str(out)))
    print(f"{args.n - len(jobs)} colonies already done, {len(jobs)} to simulate", flush=True)

    t0 = time.time()
    if args.workers > 1 and jobs:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            for fut in as_completed([ex.submit(_run, j) for j in jobs]):
                print(fut.result(), f"[{time.time() - t0:.0f}s]", flush=True)
    else:
        for j in jobs:
            print(_run(j), flush=True)
    if not args.no_combine:
        combine(out, params)


if __name__ == "__main__":
    main()
