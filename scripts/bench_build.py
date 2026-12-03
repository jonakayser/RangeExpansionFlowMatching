#!/usr/bin/env python
"""Build a benchmark suite's ground truth (simulator restarts from each test state).

    python scripts/bench_build.py --suite cpu_small --workers 4

Resumable: cases already built are kept. The manifest's ``suite_checksum`` must be the same
on every machine that builds the same suite.
"""

from __future__ import annotations

import argparse
import json

from refm.bench.build import build_suite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="cpu_small")
    ap.add_argument("--out", default="data/bench")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    d = build_suite(args.suite, args.out, args.workers, log=lambda s: print(s, flush=True))
    m = json.loads((d / "manifest.json").read_text())
    print(f"suite {args.suite}: complete={m['complete']}, checksum {m['suite_checksum']}")


if __name__ == "__main__":
    main()
