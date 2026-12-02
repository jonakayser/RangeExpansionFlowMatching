import numpy as np

from refm.baselines import BoundaryWalk, _merge, _render, fit_boundary_walk, rollout_boundary_walk, type_speeds
from refm.data import RingTrajectory


def test_merge_and_render():
    assert _merge([[0.1, 0.2], [0.15, 0.3], [0.5, 0.4]]) == [[0.1, 0.3]]
    m = _merge([[0.9, 1.05], [0.02, 0.1]])  # wraps onto the first
    assert len(m) == 1 and np.isclose(m[0][0], 0.9) and np.isclose(m[0][1], 1.1)
    f = _render(np.array([[0.9, 1.1]]), 10)
    np.testing.assert_allclose(f, [1, 0, 0, 0, 0, 0, 0, 0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(_render(np.array([[0.05, 0.15]]), 10)[:2], [0.5, 0.5])


def test_type_speeds():
    f = np.array([1, 1, 0, 0], float)
    g = np.array([2, 2, 1, 1], float)
    assert type_speeds(f, g) == (1.0, 2.0)


def test_neutral_deterministic_keeps_sectors():
    n = 64
    f0 = np.zeros(n)
    f0[10:20] = 1
    r0 = np.full(n, 100.0)
    plan = np.zeros(100)
    ens = rollout_boundary_walk(BoundaryWalk(alpha=1.0, diffusion=0.0), f0, r0, np.full(n, 5.0), 10, plan, 30, 4, 2)
    np.testing.assert_allclose(ens[0].fraction[-1], f0, atol=1e-9)
    np.testing.assert_allclose(ens[0].radius[-1], 100 + 5 * 20)


def test_treatment_lets_resistant_spread():
    n = 128
    f0 = np.zeros(n)
    f0[60:68] = 1
    plan = np.r_[np.zeros(20), np.ones(100)]
    ens = rollout_boundary_walk(BoundaryWalk(alpha=0.5, diffusion=0.0), f0, np.full(n, 200.0), np.full(n, 5.0),
                                20, plan, 60, 4, 1)
    tr = ens[0]
    assert tr.fraction[-1].sum() > f0.sum() + 10  # sector widens over the arrested sensitive front
    assert tr.radius[-1][0] == 200.0  # sensitive bins do not grow
    assert tr.radius[-1][64] > 300


def test_fit_recovers_parameters_from_own_rollouts():
    rng = np.random.default_rng(0)
    n, trajs = 256, []
    true = BoundaryWalk(alpha=0.3, diffusion=4.0)
    for s in range(30):
        f0 = np.zeros(n)
        for a in rng.choice(n, 4, replace=False):
            f0[a:a + 12] = 1
        g = np.where(f0 > 0.5, 5.5, 5.0)  # resistant 10% faster
        tr = rollout_boundary_walk(true, f0, np.full(n, 600.0), g, 2, np.zeros(300), 80, 2, 1, seed=s)[0]
        tr.meta["treatment_plan"] = [0] * 300
        trajs.append(tr)
    fit = fit_boundary_walk(trajs)
    assert 0.15 < fit.alpha < 0.45
    assert 1.5 < fit.diffusion < 10
