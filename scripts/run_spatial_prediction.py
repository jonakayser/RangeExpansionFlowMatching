#!/usr/bin/env python
"""Run the spatial_prediction lattice simulation and extract rings from its full-resolution grid.

The simulation code is used unchanged from a checkout of KayserLab/spatial_prediction
(``src/simulation/Simulation.py``, parameters from ``config/simulation.yaml``). Each
colony is simulated as usual; at every save step we additionally read the
full-resolution lattice (``upscale_factor`` x finer than the stored 256-px images)
and extract a ring from it, so sectors narrower than one image pixel are kept.

Two files are written:

* ``--out-rings``: ring dataset from the full-resolution grid (cell units),
* ``--out-hdf5`` (optional): the usual 256-px frames in spatial_prediction's own
  format, which ``scripts/convert_spatial_prediction.py`` turns into rings too.

Example::

    python scripts/run_spatial_prediction.py --repo ../spatial_prediction \
        --n 8 --workers 4 --treatment full --delay 75 --set neutral_growth=true \
        --out-rings data/sp_fullres_rings.h5 --out-hdf5 data/sp_frames.hdf5

Compatibility shims (applied only inside this process, the checkout is not modified):

* ``src/Helper.py`` imports torch for its dataset classes; the simulation never
  uses it, so a minimal stand-in is installed when torch is missing.
* Pillow >= 11 rejects int64 images, which ``Simulation`` passes to
  ``Image.fromarray`` on Linux; such arrays are cast to int32 (values are 0..2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from refm.data import RingTrajectory, save_rings
from refm.rings import estimate_center, extract_ring, n_bins_for_radius


def _install_shims() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        def mod(name, **attrs):
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m
            return m

        data = mod("torch.utils.data", Dataset=object, DataLoader=object)
        mod("torch.utils.data.distributed", DistributedSampler=object)
        mod("torch", utils=mod("torch.utils", data=data), nn=mod("torch.nn", Module=object),
            distributed=mod("torch.distributed"))

    import PIL.Image as Image

    if not getattr(Image.fromarray, "_refm_int32", False):
        original = Image.fromarray

        def fromarray(obj, *args, **kwargs):
            if isinstance(obj, np.ndarray) and obj.dtype == np.int64:
                obj = obj.astype(np.int32)
            return original(obj, *args, **kwargs)

        fromarray._refm_int32 = True
        Image.fromarray = fromarray


def _import_simulation(repo: str):
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "simulation", "Simulation.py")):
        raise FileNotFoundError(f"{repo} does not look like a spatial_prediction checkout")
    os.chdir(repo)  # the project locates its root from the working directory (setup.py)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _install_shims()
    import src.Helper as Helper
    import src.simulation.Simulation as Sim

    return Helper, Sim


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _run_one(job):
    repo, params, band_depth, min_gap = job
    Helper, Sim = _import_simulation(repo)
    sim = Sim.Simulation(params)
    n_bins = n_bins_for_radius(params["picture_size"] * (params["upscale_factor"] if params["upscale"] else 1) / 2)
    rings, center = [], []
    encode = sim.encode

    def encode_and_capture(colony):  # called once per save step, right after the step
        lab = sim.colony.astype(np.int8)
        if not center:
            center.append(estimate_center(lab))
        rings.append(extract_ring(lab, center[0], n_bins, band_depth=band_depth, min_gap=min_gap))
        return encode(colony)

    sim.encode = encode_and_capture
    t0 = time.time()
    data = sim._simulation([1, 0])[0][0]
    plan = np.asarray(data["treatment_plan"], dtype=np.int64)
    steps = np.asarray(data["save_steps"], dtype=np.int64)
    attrs = {k: float(data[k]) for k in ("proliferation_rate_sensitive", "proliferation_rate_resistant",
                                         "mixing_ratio", "colony_radius")}
    attrs["random_seed"] = int(data["random_seeds"][0])
    traj = RingTrajectory(
        fraction=np.stack([r.fraction for r in rings]),
        radius=np.stack([r.radius for r in rings]),
        n_crossings=np.stack([r.n_crossings for r in rings]),
        time=steps.astype(np.float64),
        treatment_on=plan[np.clip(steps, 0, len(plan) - 1)].astype(bool),
        center=center[0],
        meta={
            "source": "spatial_prediction/full_grid",
            "simulator": "spatial_prediction.Simulation",
            "run_id": params["run_id"],
            "treatment_plan": plan.tolist(),
            "attrs": attrs,
            "params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None)))},
            "band_depth": band_depth,
            "min_gap": min_gap,
            "seconds": round(time.time() - t0, 1),
        },
    )
    return traj, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.environ.get("SPATIAL_PREDICTION_ROOT", "../spatial_prediction"))
    ap.add_argument("--config", default="config/simulation.yaml", help="relative to --repo")
    ap.add_argument("--n", type=int, default=4, help="number of colonies")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1, help="base run_id; colony i uses run_id = seed * 1000 + i")
    ap.add_argument("--treatment", default=None, help="treatment_strategy (default: from the config)")
    ap.add_argument("--delay", type=int, nargs="+", default=None,
                    help="treatment delay(s) in steps, cycled over colonies (default: config treat_steps)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries (JSON values)")
    ap.add_argument("--band-depth", type=float, default=3.0, help="cell widths")
    ap.add_argument("--min-gap", type=float, default=2.0, help="cell widths")
    ap.add_argument("--out-rings", required=True)
    ap.add_argument("--out-hdf5", default=None)
    args = ap.parse_args()

    out_rings = os.path.abspath(args.out_rings)
    out_hdf5 = os.path.abspath(args.out_hdf5) if args.out_hdf5 else None
    repo = os.path.abspath(args.repo)
    Helper, Sim = _import_simulation(repo)
    base = Helper.load_yaml_config(os.path.join(repo, args.config))["simulation"]
    base.update(check_seeds=False, cores=1, train_split=1.0, run_number=0, sim_iterations=1, make_gif=False)
    if args.treatment:
        base["treatment_strategy"] = args.treatment
    for item in args.set:
        key, _, value = item.partition("=")
        base[key] = _parse_value(value)
    delays = args.delay or base["treat_steps"]

    jobs = []
    for i in range(args.n):
        params = dict(base, run_id=args.seed * 1000 + i, treatment_delay=int(delays[i % len(delays)]))
        jobs.append((repo, params, args.band_depth, args.min_gap))

    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_run_one, jobs))
    else:
        results = [_run_one(j) for j in jobs]
    trajs = [r[0] for r in results]
    save_rings(out_rings, trajs, attrs={"generator": "scripts/run_spatial_prediction.py", "args": vars(args)},
               time_unit="step")
    print(f"{len(trajs)} colonies in {time.time() - t0:.0f}s; rings ({trajs[0].n_bins} bins) -> {out_rings}")
    if out_hdf5:
        sim = Sim.Simulation(base)
        # Helper._save_dataset reads colony j's seed as random_seeds[j], as in one multi-colony run
        seeds = [r[1]["random_seeds"][0] for r in results]
        colonies = [dict(r[1], random_seeds=seeds) for r in results]
        Helper.save_hdf5(out_hdf5, sim, [colonies], [[]], num_cores=1, train_cores=1,
                         sequence_name="colony", write_mode="w")
        print(f"{base['picture_size']}-px frames -> {out_hdf5}")


if __name__ == "__main__":
    main()
