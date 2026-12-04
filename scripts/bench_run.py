#!/usr/bin/env python
"""Run methods on a built benchmark suite.

    python scripts/bench_run.py --suite cpu_small --method persistence --method walk:data/lattice_v2 \
        --method ar:runs/ar_v2 --method kymo:runs/kymo_v2

Method specs: ``persistence``, ``walk[:<dataset>]``, ``ar:<model dir>[:dt]``, ``kymo:<model dir>``.
Results go to ``results/bench/<suite>/<method>/result.json``; then run bench_report.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from refm.bench.methods import make_method
from refm.bench.run import report, run_method


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--method", action="append", required=True)
    ap.add_argument("--members", type=int, default=None, help="default: the suite's simulator ensemble size")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--euler-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    out = Path(args.out) / args.suite
    suite_dir = Path(args.bench_dir) / args.suite
    eval_bins = json.loads((suite_dir / "manifest.json").read_text())["suite"]["eval_bins"]
    for spec in args.method:
        method = make_method(spec, device=args.device, euler_steps=args.euler_steps, cache_dir=out / "_cache",
                             eval_bins=eval_bins)
        print(f"{method.label}:", flush=True)
        run_method(method, suite_dir, out, members=args.members, seed=args.seed,
                   log=lambda s: print(s, flush=True))
    print(report(out))


if __name__ == "__main__":
    main()
