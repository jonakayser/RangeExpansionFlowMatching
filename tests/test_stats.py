import numpy as np
import pytest

from refm.data import RingTrajectory
from refm.stats import (
    bulge,
    interval_coverage,
    rank_histogram,
    roughness,
    sector_count,
    sector_edges,
    sector_runs,
    sector_survival,
    sector_widths,
    summarize,
    takeover_time,
    track_sectors,
    wasserstein1,
)


def test_sector_runs_wraparound_and_full():
    f = np.array([1, 1, 0, 0, 1, 0, 0, 1], float)
    assert sector_runs(f) == [(4, 1), (7, 3)]
    assert sector_runs(np.ones(5)) == [(0, 5)]
    assert sector_runs(np.zeros(5)) == []
    assert sector_count(np.array([np.nan, 1, 0])) == 1


def test_sector_edges_subbin():
    f = np.zeros(10)
    f[3:5] = 1
    f[2] = 0.25  # resistant share left of the run
    f[5] = 0.5
    np.testing.assert_allclose(sector_edges(f), [[(3 - 0.25) / 10, (5 + 0.5) / 10]])


def test_sector_widths_in_cells():
    n, r = 100, 50.0
    f = np.zeros(n)
    f[10:20] = 1
    f[20] = 0.5
    w = sector_widths(f, np.full(n, r))
    np.testing.assert_allclose(w, [10.5 * 2 * np.pi * r / n])


def make_traj(frames, time=None, treat=None):
    frames = np.asarray(frames, float)
    T, N = frames.shape
    return RingTrajectory(
        fraction=frames, radius=np.full((T, N), 10.0) + np.arange(T)[:, None],
        time=np.arange(T, dtype=float) if time is None else time,
        treatment_on=np.zeros(T, bool) if treat is None else treat,
    )


def test_tracking_merge_and_extinction():
    a = [1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0]  # three sectors (ids 0, 1, 2)
    b = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]  # 0 and 1 merge, 2 dies
    c = [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    tr = make_traj([a, b, c])
    lin = track_sectors(tr)
    assert lin[0] == [frozenset({0}), frozenset({1}), frozenset({2})]
    assert lin[1] == [frozenset({0, 1})]
    alive = sector_survival(tr)
    np.testing.assert_array_equal(alive, [[1, 1, 1], [1, 1, 0], [1, 1, 0]])


def test_takeover_time():
    T, N = 6, 8
    f = np.zeros((T, N))
    f[3, :4] = 1  # 0.5
    f[4:, :] = 1
    tr = make_traj(f, treat=np.array([0, 0, 1, 1, 1, 1], bool))
    assert takeover_time(tr, 0.5) == pytest.approx(1.0)
    assert takeover_time(tr, 0.9) == pytest.approx(1.8)
    assert np.isnan(takeover_time(make_traj(f)))


def test_shape_stats():
    r = 10 + np.cos(np.linspace(0, 2 * np.pi, 64, endpoint=False))
    assert roughness(r) == pytest.approx(np.sqrt(0.5), rel=1e-6)
    assert bulge(r) == pytest.approx(1.0, rel=1e-6)


def test_summarize_runs():
    tr = make_traj([[1, 0, 0, 1], [1, 0, 0, 0]], treat=np.array([0, 1], bool))
    s = summarize(tr)
    np.testing.assert_array_equal(s.sector_count, [1, 1])
    np.testing.assert_array_equal(s.surviving_initial_sectors, [1, 1])


def test_wasserstein_and_calibration_tools():
    rng = np.random.default_rng(0)
    a = rng.normal(size=4000)
    assert wasserstein1(a, a + 1.0) == pytest.approx(1.0, abs=1e-9)
    assert wasserstein1(a, rng.normal(size=4000)) < 0.08
    truth = rng.normal(size=500)
    ens = [rng.normal(size=200) for _ in truth]
    assert interval_coverage(truth, ens, 0.8) == pytest.approx(0.8, abs=0.06)
    ranks = rank_histogram(truth, ens)
    hist = np.histogram(ranks, bins=4, range=(0, 201))[0]
    assert hist.min() > 90  # roughly flat
