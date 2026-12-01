import numpy as np
import pytest

from refm.sim import EdenParams, generate_eden_dataset, sample_eden_params, simulate_eden_rings


def test_simulate_eden_rings():
    p = EdenParams(r0=10, p_resistant=0.2, r_max=120, t_treatment=20.0)
    tr = simulate_eden_rings(p, [0, 10, 20, 30], 128, seed=0)
    assert tr.ring.shape == (4, 2, 128)
    np.testing.assert_array_equal(tr.treatment_on, [False, False, True, True])
    assert np.all(np.diff(tr.radius.mean(axis=1)) >= 0)
    assert tr.meta["source"] == "eden" and tr.meta["params"]["t_treatment"] == 20.0
    np.testing.assert_allclose(tr.radius[0], 10.0, atol=0.75)


def test_truncates_at_r_max():
    p = EdenParams(r0=10, r_max=40)
    with pytest.warns(UserWarning, match="r_max"):
        tr = simulate_eden_rings(p, [0, 10, 1000], 64, seed=0)
    assert tr.n_frames == 2


def test_dataset_independent_of_workers():
    params = [EdenParams(r0=8, p_resistant=0.3, r_max=60)] * 3
    a = generate_eden_dataset(params, [0, 5, 10], 64, seed=7, workers=1)
    b = generate_eden_dataset(params, [0, 5, 10], 64, seed=7, workers=2)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.ring, y.ring)
    assert not np.array_equal(a[0].ring, a[1].ring)


def test_sample_params():
    rng = np.random.default_rng(0)
    ps = sample_eden_params(
        200, EdenParams(), rng, p_resistant=(0.01, 0.1), cost=(0.0, 0.1),
        treated_fraction=0.5, t_treatment=(50, 100),
    )
    treated = [p for p in ps if p.t_treatment is not None]
    assert 70 < len(treated) < 130
    assert all(50 <= p.t_treatment <= 100 for p in treated)
    assert all(0.9 <= p.rate_resistant <= 1.0 for p in ps)
    assert all(0.01 <= p.p_resistant <= 0.1 for p in ps)
