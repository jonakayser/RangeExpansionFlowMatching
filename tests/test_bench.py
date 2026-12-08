"""Benchmark at toy size: build a tiny suite, run reference methods, compare and report."""
import json

import numpy as np
import pytest

from refm.baselines import BoundaryWalk
from refm.bench.build import build_suite, load_case
from refm.bench.methods import BoundaryWalkMethod, CaseInput, Persistence, baseline_bins, make_method
from refm.bench.metrics import HEADLINE, birth_rate, compare
from refm.data import RingTrajectory
from refm.bench.run import report, run_method
from refm.bench.suites import get_suite


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench")
    return build_suite("tiny", root, workers=1, log=lambda s: None)


def test_suites_are_balanced():
    s = get_suite("cpu_small")
    assert len(s.cases) == 12 and len({c.seed for c in s.cases}) == 12
    fit = np.array([c.fitness for c in s.cases])
    assert (np.abs(fit) < 0.05).sum() == 8 and (fit < 0).sum() == 6
    assert {c.onset for c in s.cases} == {None, 46, 78, 110}
    assert all(c.seed < 202600000 and c.seed >= 7_000_000 for c in s.cases)  # never a training seed
    full = get_suite("full")
    assert len(full.cases) == 48 and full.members == 64


def test_build_is_deterministic(tiny, tmp_path):
    again = build_suite("tiny", tmp_path, workers=1, log=lambda s: None)
    a = json.loads((tiny / "manifest.json").read_text())
    b = json.loads((again / "manifest.json").read_text())
    assert a["complete"] and a["suite_checksum"] == b["suite_checksum"]
    hist, sims = load_case(tiny, "c00")
    assert hist.time[-1] == 8 and len(sims) == 4
    np.testing.assert_array_equal(sims[0].time, [8, 16, 24])
    # all restarts start from the same state, then differ
    np.testing.assert_array_equal(sims[0].fraction[0], sims[1].fraction[0])
    assert not np.array_equal(sims[0].radius[-1], sims[1].radius[-1])


def test_treatment_plan_of_cases(tiny):
    _, sims = load_case(tiny, "c01")  # onset 16
    case = next(c for c in get_suite("tiny").cases if c.case_id == "c01")
    assert next(c for c in get_suite("tiny").cases if c.case_id == "c02").onset == 16
    assert case.onset == 16
    np.testing.assert_array_equal(sims[0].treatment_on, [False, True, True])


def test_compare_of_simulator_with_itself_is_small(tiny):
    _, sims = load_case(tiny, "c01")
    sims = [s.pool(32) for s in sims]
    res = compare(sims, sims, onset=16)
    assert res["final_fraction_w1"] == 0 and res["radius_drift"] == 0 and res["takeover_w1"] == 0


def _ring_traj(f, dt=10.0):
    return RingTrajectory(fraction=f, radius=np.ones_like(f), time=dt * np.arange(len(f)),
                          treatment_on=np.zeros(len(f), bool))


def test_sector_birth_rate():
    """A birth is a resistant run with no resistant bin on or next to it in the previous frame."""
    f = np.zeros((4, 16))
    f[0, 2:5] = 1
    f[1, 3:6] = 1  # moved by one bin: not a birth
    f[2, 3:6], f[2, 10:12] = 1, 1  # 10-11 from nothing: a birth
    f[3, 2:5], f[3, 12:14] = 1, 1  # 12-13 touches 11: not a birth
    assert birth_rate([_ring_traj(f)]) == pytest.approx(100 / 30)  # one birth in 30 steps
    g = np.zeros((2, 16))
    g[0, 1], g[1, [15, 0]] = 1, 1  # next to bin 1 across bin 0: not a birth
    assert birth_rate([_ring_traj(g)]) == 0
    g[1] = 0
    g[1, 3] = 0.6  # one empty bin between: a birth (and the 50 % threshold applies)
    assert birth_rate([_ring_traj(g, dt=4.0)]) == pytest.approx(25.0)
    g[1, 3] = 0.4
    assert birth_rate([_ring_traj(g, dt=4.0)]) == 0


def test_run_reference_methods_and_report(tiny, tmp_path):
    out = tmp_path / "results"
    for m in (Persistence(), BoundaryWalkMethod(BoundaryWalk(alpha=0.8, diffusion=5.0))):
        m.n_bins = 64
        r = run_method(m, tiny, out, log=lambda s: None)
        assert set(HEADLINE) <= set(r["cases"]["c00"]) and r["summary"]["all"]["n"] == 3
        assert r["summary"]["all"]["sector_births"] >= 0 and r["summary"]["all"]["sector_births_sim"] >= 0
    text = report(out)
    assert "noise floor" in text and "persistence" in text and "walk" in text and "Sector births" in text
    # a reference cache from before the birth metric gets it added
    ref_path = out / "reference.json"
    ref = json.loads(ref_path.read_text())
    births = ref["cases"]["c00"].pop("sector_births")
    ref_path.write_text(json.dumps(ref))
    run_method(Persistence(n_bins=64), tiny, out, log=lambda s: None)
    assert json.loads(ref_path.read_text())["cases"]["c00"]["sector_births"] == pytest.approx(births)
    assert json.loads((out / "summary.json").read_text())["methods"]


def test_paired_differences():
    from refm.bench.compare import paired

    base = {f"c{i}": {"m": 1.0} for i in range(6)}
    other = {f"c{i}": {"m": 0.9 if i < 4 else 1.2 if i == 5 else 1.0} for i in range(6)}
    p = paired(base, other, list(base), "m")
    assert p["diff"] == pytest.approx((4 * -0.1 + 0.2) / 6)
    assert (p["better"], p["worse"], p["n"]) == (4, 1, 6) and p["lo"] <= p["diff"] <= p["hi"]
    base["c0"]["m"] = None  # cases without the metric are left out
    assert paired(base, other, list(base), "m")["n"] == 5 and paired(base, other, ["c0"], "m") is None


def test_compare_methods_with_a_repeat_of_the_baseline(tiny, tmp_path):
    from refm.bench.compare import compare_methods, compare_report

    out, rep = tmp_path / "a", tmp_path / "b"
    walk = BoundaryWalkMethod(BoundaryWalk(alpha=0.8, diffusion=5.0))
    walk.n_bins = 64
    res = {m.label: run_method(m, tiny, out, log=lambda s: None) for m in (Persistence(n_bins=64), walk)}
    run_method(walk, tiny, rep, seed=1, log=lambda s: None)
    comp = compare_methods(tiny, out, walk.label, ["persistence"], repeat_dir=rep)
    assert comp["groups"]["all"] == 3 and comp["repeat_seed"] == 1
    d = comp["methods"]["persistence"]["all"]["final_fraction_w1"]
    assert d["n"] == 3 and d["diff"] == pytest.approx(res["persistence"]["summary"]["all"]["final_fraction_w1"]
                                                      - res[walk.label]["summary"]["all"]["final_fraction_w1"])
    births = comp["methods"]["persistence"]["all"]["births_error"]
    assert births is not None and births["n"] == 3
    assert "baseline again, sampling seed 1" in compare_report(comp, ["all"])
    with pytest.raises(ValueError, match="same sampling seed"):
        compare_methods(tiny, out, walk.label, ["persistence"], repeat_dir=out)


def test_compare_script_prints_to_a_cp1252_stdout(tiny, tmp_path):
    """A redirected stdout on Windows is cp1252, which has no "−"; the script must still print."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    walk = BoundaryWalkMethod(BoundaryWalk(alpha=0.8, diffusion=5.0))
    walk.n_bins = 64
    for m in (Persistence(n_bins=64), walk):
        run_method(m, tiny, tmp_path / tiny.name, log=lambda s: None)
    script = Path(__file__).resolve().parents[1] / "scripts" / "bench_compare.py"
    proc = subprocess.run([sys.executable, str(script), "--suite", tiny.name, "--bench-dir", str(tiny.parent),
                           "--out", str(tmp_path), "--baseline", walk.label, "--method", "persistence"],
                          capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert "method − baseline" in proc.stdout.decode("utf-8")


def test_baselines_run_at_a_multiple_of_the_evaluation_resolution(tmp_path):
    assert [baseline_bins(n) for n in (None, 32, 128, 256, 512, 96)] == [256, 256, 256, 256, 512, 288]
    assert make_method("persistence", eval_bins=128).n_bins == 256
    assert make_method("persistence", eval_bins=512).n_bins == 512
    # the walk is fitted and run at the same resolution (a cached fit needs no dataset)
    cache = tmp_path / "_cache"
    cache.mkdir()
    (cache / "walk_lattice_x_512.json").write_text(json.dumps(BoundaryWalk(alpha=0.8, diffusion=5.0).to_dict()))
    m = make_method("walk:data/lattice_x", cache_dir=cache, eval_bins=512)
    assert m.n_bins == 512 and m.label == "walk:lattice_x" and m.params.alpha == 0.8


def test_run_method_rejects_a_resolution_the_suite_cannot_pool(tiny, tmp_path):
    with pytest.raises(ValueError, match="48 bins"):
        run_method(Persistence(n_bins=48), tiny, tmp_path, log=lambda s: None)  # tiny compares at 32 bins
    assert not (tmp_path / "persistence").exists()


def test_case_input_and_persistence(tiny):
    hist, sims = load_case(tiny, "c00")
    x = CaseInput("c00", hist, np.zeros(30), np.asarray(sims[0].time))
    p = Persistence()
    p.n_bins = 64
    out = p.predict(x, 3)
    assert len(out) == 3 and out[0].n_bins == 64
    np.testing.assert_array_equal(out[0].time, [8, 16, 24])
    assert np.all(np.diff(out[0].radius.mean(1)) >= 0)


def test_export_for_review_page(tiny, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    results = tmp_path / "results"
    m = Persistence()
    m.n_bins = 64
    run_method(m, tiny, results / "tiny", log=lambda s: None)
    out = tmp_path / "bench_review.json"
    (tmp_path / "compare.json").write_text(json.dumps({"baseline": "persistence"}))
    subprocess.run([sys.executable, str(root / "scripts/export_bench_review.py"), "--suite", "tiny",
                    "--bench-dir", str(tiny.parent), "--results", str(results), "--out", str(out),
                    "--compare", str(tmp_path / "compare.json")],
                   check=True, capture_output=True)
    d = json.loads(out.read_text())  # strict JSON
    assert d["compare"]["baseline"] == "persistence"
    assert d["suite"]["name"] == "tiny" and set(d["cases"]) == {"c00", "c01", "c02"}
    assert "persistence" in d["cases"]["c00"]["kymos"] and d["cases"]["c00"]["kymos"]["simulator"]
