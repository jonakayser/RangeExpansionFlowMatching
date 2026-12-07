#!/usr/bin/env python
"""Collect benchmark results, training curves and example kymographs into one JSON for the review page.

    python scripts/export_bench_review.py --suite cpu_small --runs runs/ar_v2 runs/ar_hist_v2 runs/kymo_v2 --out bench_review.json

``--methods`` keeps only the listed method labels (default: every result of the suite).
``--compare`` adds a paired comparison written by ``bench_compare.py``.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

from refm.bench.build import load_case
from refm.data import load_rings


def clean(obj):
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    return obj


def kymo(tr, n_bins):
    t = tr.pool(n_bins)
    f = np.round(np.clip(np.nan_to_num(t.fraction), 0, 1) * 250).astype(np.uint8)
    return {"T": t.n_frames, "N": n_bins, "time": t.time.tolist(), "f": base64.b64encode(f.tobytes()).decode()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--results", default="results/bench")
    ap.add_argument("--runs", nargs="*", default=[], help="model directories whose training curves to include")
    ap.add_argument("--methods", nargs="*", default=None, help="method labels to include (default: all)")
    ap.add_argument("--compare", default=None, help="JSON written by bench_compare.py, shown as a paired table")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bench = Path(args.bench_dir) / args.suite
    res_dir = Path(args.results) / args.suite
    manifest = json.loads((bench / "manifest.json").read_text())
    ref = json.loads((res_dir / "reference.json").read_text())["cases"]
    results = {}
    for p in sorted(res_dir.glob("*/result.json")):
        r = json.loads(p.read_text())
        if args.methods is None or r["method"] in args.methods:
            results[r["method"]] = (r, p.parent)
    if args.methods is not None and set(args.methods) - set(results):
        raise SystemExit(f"no results for {sorted(set(args.methods) - set(results))} in {res_dir}")
    suite = manifest["suite"]
    n_eval = suite["eval_bins"]
    keep = ("resistant_fraction", "sector_count", "mean_radius")
    cases = {}
    for c in suite["cases"]:
        cid = c["case_id"]
        rc = ref[cid]
        entry = {"info": c, "time": rc["time"], "floor": rc["floor"], "sector_births": rc.get("sector_births"),
                 "ref": {k: {q: rc[q][k] for q in ("mean_series", "q10_series", "q90_series")} for k in keep},
                 "ref_survival": rc["survival"], "methods": {}, "kymos": {}}
        _, sims = load_case(bench, cid)
        entry["kymos"]["simulator"] = [kymo(sims[0], n_eval), kymo(sims[1], n_eval)]
        for label, (r, d) in results.items():
            rcase = r["cases"][cid]
            entry["methods"][label] = {
                **{m: rcase[m] for m in ("final_fraction_w1", "takeover_w1", "survival_brier", "radius_drift",
                                         "radius_bias", "coverage80_final_fraction", "fractional_bins")},
                "sector_births": rcase.get("sector_births"),
                "series": {k: {q: rcase[q][k] for q in ("mean_series", "q10_series", "q90_series")} for k in keep},
                "survival": rcase["survival"],
            }
            mf = d / f"{cid}_members.h5"
            if mf.exists():
                entry["kymos"][label] = [kymo(t, n_eval) for t in load_rings(mf)[0][:2]]
        cases[cid] = entry
    training = {}
    for run in args.runs:
        run = Path(run)
        if (run / "history.json").exists():
            hist = json.loads((run / "history.json").read_text())
            if hist.get("seconds") is None and (run / "train.log").exists():  # older runs: last "(Ns)" in the log
                found = re.findall(r"\((\d+)s\)", (run / "train.log").read_text(encoding="utf-8"))
                hist["seconds"] = float(found[-1]) if found else None
            training[run.name] = {"history": hist, "config": json.loads((run / "config.json").read_text())}
    out = {"suite": {k: suite[k] for k in ("name", "notes", "members", "eval_bins", "ring_bins", "version")}
                    | {"checksum": manifest["suite_checksum"], "cases": suite["cases"]},
           "methods": {label: {"summary": r["summary"], "seconds_per_case": r["seconds_per_case"],
                               "native_bins": r["native_bins"], "members": r["members"]}
                       for label, (r, _) in results.items()},
           "cases": cases, "training": training}
    if args.compare:
        out["compare"] = json.loads(Path(args.compare).read_text())
    Path(args.out).write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB); methods {list(results)}")


if __name__ == "__main__":
    main()
