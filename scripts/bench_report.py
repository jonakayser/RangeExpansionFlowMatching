#!/usr/bin/env python
"""Compare all methods run on a suite: writes report.md and summary.json next to the results.

    python scripts/bench_report.py --suite cpu_small
"""

from __future__ import annotations

import argparse
from pathlib import Path

from refm.bench.run import report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--method", action="append", default=None, help="restrict to these method labels")
    args = ap.parse_args()
    print(report(Path(args.out) / args.suite, args.method))


if __name__ == "__main__":
    main()
