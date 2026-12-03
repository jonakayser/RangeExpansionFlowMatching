"""Build the ground truth of a benchmark suite: simulator restarts from each test state.

For every case the colony is simulated (untreated) to ``start``, recording full-grid
rings every 2 steps as its *history*. From that state the simulator is restarted
``members`` times with independent generators and the case's treatment plan; each
restart records rings at the case's output times. Files per case:

* ``<case>_history.h5``  one trajectory, steps 0, 2, ..., start
* ``<case>_sim.h5``      ``members`` trajectories at ``out_times``

``manifest.json`` stores the suite definition and an integer checksum of every
restart's final lattice (resistant and sensitive cell counts). The lattice simulation is
exact integer arithmetic on the same random numbers on every platform, so two machines
that built the same suite must report the same checksum.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..data.format import RingTrajectory, load_rings, save_rings
from ..rings.extract import extract_ring
from ..sim.lattice import LatticeColony
from .suites import BenchCase, Suite, get_suite


def replicate_seed(case: BenchCase, member: int) -> int:
    return int(np.random.SeedSequence([case.seed, member]).generate_state(1, dtype=np.uint64)[0] >> 1)


def _params(case: BenchCase, suite: Suite) -> dict:
    p = case.params(num_steps=int(suite.extra.get("num_steps", 161)))
    for k in ("picture_size", "upscale_factor"):
        if k in suite.extra:
            p[k] = suite.extra[k]
    if "colony_radius" in suite.extra:
        p["colony_radius_low"] = p["colony_radius_high"] = suite.extra["colony_radius"]
    return p


def _ring(col: LatticeColony, suite: Suite):
    return extract_ring(col.colony, col.center, suite.ring_bins, band_depth=3.0, min_gap=2.0, fold_depth=suite.fold_depth)


def _traj(rings, times, plan, meta) -> RingTrajectory:
    plan = np.asarray(plan)
    t = np.asarray(times, float)
    return RingTrajectory(fraction=np.stack([r.fraction for r in rings]), radius=np.stack([r.radius for r in rings]),
                          n_crossings=np.stack([r.n_crossings for r in rings]), time=t,
                          treatment_on=plan[np.clip(t.astype(int), 0, len(plan) - 1)].astype(bool), meta=meta)


def simulate_to_start(case: BenchCase, suite: Suite) -> tuple[LatticeColony, RingTrajectory]:
    """Untreated simulation up to ``case.start`` with history rings every 2 steps."""
    col = LatticeColony.new(_params(case, suite), case.seed)
    col.treatment_plan = [0] * col.num_steps
    rings, times = [], []
    while col.step <= case.start:  # the ring at step s is taken after running step s
        col.run_step()
        s = col.step - 1
        if s % 2 == 0:
            rings.append(_ring(col, suite))
            times.append(s)
    meta = {"source": "bench history", "case": case.case_id, "seed": case.seed, "treatment_plan": col.treatment_plan,
            "fitness": case.fitness}
    hist = _traj(rings, times, col.treatment_plan, meta)
    hist.center = col.center
    return col, hist


def build_case(case: BenchCase, suite: Suite, out_dir: Path) -> dict:
    t0 = time.time()
    col, hist = simulate_to_start(case, suite)
    plan = case.treatment_plan(col.num_steps)
    members, counts = [], []
    out_times = set(int(t) for t in case.out_times)
    for m in range(suite.members):
        rep = col.restart(replicate_seed(case, m), treatment_plan=plan)
        rings, times = [_ring(rep, suite)], [case.start]
        while rep.step <= case.end:
            rep.run_step()
            s = rep.step - 1
            if s in out_times and s > case.start:
                rings.append(_ring(rep, suite))
                times.append(s)
        meta = {"source": "bench simulator", "case": case.case_id, "member": m, "seed": case.seed,
                "replicate_seed": replicate_seed(case, m), "treatment_plan": plan, "fitness": case.fitness}
        tr = _traj(rings, times, plan, meta)
        tr.center = rep.center
        members.append(tr)
        counts.append([int(np.count_nonzero(rep.colony == 1)), int(np.count_nonzero(rep.colony == 2))])
    save_rings(out_dir / f"{case.case_id}_history.h5", [hist], time_unit="step")
    save_rings(out_dir / f"{case.case_id}_sim.h5", members, time_unit="step")
    start_counts = [int(np.count_nonzero(col.colony == 1)), int(np.count_nonzero(col.colony == 2))]
    digest = hashlib.sha256(json.dumps([start_counts, counts]).encode()).hexdigest()
    return {"case": case.case_id, "checksum": digest, "start_counts": start_counts, "seconds": round(time.time() - t0, 1)}


def _job(args):
    name, case_id, out_dir = args
    suite = get_suite(name)
    case = next(c for c in suite.cases if c.case_id == case_id)
    return build_case(case, suite, Path(out_dir))


def build_suite(name: str, out_root: str | Path = "data/bench", workers: int = 1, log=print) -> Path:
    """Build (or complete) a suite; existing cases are kept. Returns the suite directory."""
    suite = get_suite(name)
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("suite", {}).get("version", suite.version) != suite.version:
        raise RuntimeError(f"{out} holds suite version {manifest['suite']['version']}, code has {suite.version}")
    done = manifest.get("cases", {})
    todo = [c.case_id for c in suite.cases if c.case_id not in done or not (out / f"{c.case_id}_sim.h5").exists()]
    log(f"suite {name}: {len(suite.cases) - len(todo)} cases built, {len(todo)} to build")
    t0 = time.time()
    jobs = [(name, cid, str(out)) for cid in todo]
    if workers > 1 and jobs:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            futures = [ex.submit(_job, j) for j in jobs]
            for fut in as_completed(futures):
                r = fut.result()
                done[r["case"]] = r
                log(f"  {r['case']} in {r['seconds']:.0f}s [{time.time() - t0:.0f}s]")
                _write_manifest(manifest_path, suite, done)
    else:
        for j in jobs:
            r = _job(j)
            done[r["case"]] = r
            log(f"  {r['case']} in {r['seconds']:.0f}s [{time.time() - t0:.0f}s]")
            _write_manifest(manifest_path, suite, done)
    _write_manifest(manifest_path, suite, done)
    return out


def _write_manifest(path: Path, suite: Suite, done: dict) -> None:
    ordered = {c.case_id: done[c.case_id] for c in suite.cases if c.case_id in done}
    total = hashlib.sha256("".join(v["checksum"] for v in ordered.values()).encode()).hexdigest()
    path.write_text(json.dumps({"suite": suite.to_dict(), "cases": ordered, "suite_checksum": total,
                                "complete": len(ordered) == len(suite.cases)}, indent=1))


def load_case(suite_dir: str | Path, case_id: str) -> tuple[RingTrajectory, list[RingTrajectory]]:
    """(history at full resolution, simulator members at full resolution)."""
    d = Path(suite_dir)
    hist = load_rings(d / f"{case_id}_history.h5")[0][0]
    sims = load_rings(d / f"{case_id}_sim.h5")[0]
    return hist, sims
