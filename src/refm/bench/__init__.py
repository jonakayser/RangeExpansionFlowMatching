"""Benchmark: fixed test colonies with simulator ensembles as ground truth, common method interface, metrics.

Build a suite once (``scripts/bench_build.py``), run methods on it (``scripts/bench_run.py``)
and compare them (``scripts/bench_report.py``). See ``docs/benchmark.md``.
"""

from .suites import SUITES, BenchCase, Suite, get_suite

__all__ = ["SUITES", "BenchCase", "Suite", "get_suite"]
