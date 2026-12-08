#!/usr/bin/env python
"""Compare methods with a baseline case by case on one suite (all must already be scored).

    python scripts/bench_compare.py --suite cpu_small --baseline kymo:kymo6k_base --method kymo:kymo6k_time --repeat results/bench_seed1

For each case group and metric it prints the mean difference method - baseline over cases, a 90 %
bootstrap interval over cases and the number of cases better / worse. ``--repeat`` is the results
root of the baseline scored again with another seed (``bench_run.py --seed 1 --out ...``), which
shows how much a score moves from sampling alone. Writes ``compare_<baseline>.md`` and ``.json``
next to the results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from refm.bench.compare import compare_methods, compare_report


def main() -> None:
    # The report contains "−", which a redirected stdout on Windows (cp1252) cannot encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--method", action="append", required=True)
    ap.add_argument("--repeat", default=None, help="results root of the baseline scored with another seed")
    ap.add_argument("--groups", nargs="*", default=None, help="case groups to print (default: all)")
    args = ap.parse_args()
    out_dir = Path(args.out) / args.suite
    comp = compare_methods(Path(args.bench_dir) / args.suite, out_dir, args.baseline, args.method,
                           repeat_dir=None if args.repeat is None else Path(args.repeat) / args.suite)
    text = compare_report(comp, args.groups)
    stem = "compare_" + args.baseline.replace(":", "_").replace("/", "_")
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps(comp))
    print(text)


if __name__ == "__main__":
    main()
