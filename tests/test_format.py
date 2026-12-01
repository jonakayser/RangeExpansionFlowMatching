import numpy as np
import pytest

from refm.data import RingTrajectory, load_rings, save_rings


def make_traj(T=5, N=16, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return RingTrajectory(
        fraction=rng.random((T, N)),
        radius=10 + np.arange(T)[:, None] + rng.random((T, N)),
        time=np.arange(T, dtype=float),
        treatment_on=np.arange(T) >= 3,
        center=[5.0, 6.0],
        meta={"source": "test", "params": {"a": 1}},
        **kw,
    )


def test_roundtrip(tmp_path):
    trajs = [make_traj(seed=0), make_traj(T=3, seed=1)]
    path = tmp_path / "rings.h5"
    save_rings(path, trajs, attrs={"note": "x"})
    loaded, attrs = load_rings(path)
    assert attrs["n_bins"] == 16 and attrs["note"] == "x"
    assert attrs["channels"] == ("resistant_fraction", "radius")
    assert len(loaded) == 2
    for a, b in zip(trajs, loaded):
        np.testing.assert_array_equal(a.ring, b.ring)
        np.testing.assert_array_equal(a.treatment_on, b.treatment_on)
        np.testing.assert_array_equal(a.center, b.center)
        assert a.meta == b.meta


def test_ring_stacking():
    tr = make_traj()
    assert tr.ring.shape == (5, 2, 16)
    np.testing.assert_array_equal(tr.ring[:, 1], tr.radius)


def test_time_since_treatment():
    tr = make_traj()
    np.testing.assert_allclose(tr.time_since_treatment, [np.nan, np.nan, np.nan, 0, 1])
    tr.meta["t_treatment"] = 2.5  # exact onset between frames
    np.testing.assert_allclose(tr.time_since_treatment, [np.nan, np.nan, np.nan, 0.5, 1.5])


def test_validation():
    with pytest.raises(ValueError):
        make_traj().__class__(
            fraction=np.full((2, 4), 1.5), radius=np.ones((2, 4)), time=[0, 1], treatment_on=[0, 0]
        )
    with pytest.raises(ValueError):
        RingTrajectory(fraction=np.zeros((2, 4)), radius=np.ones((2, 4)), time=[1, 0], treatment_on=[0, 0])
    with pytest.raises(ValueError):
        RingTrajectory(fraction=np.zeros((2, 4)), radius=np.ones((3, 4)), time=[0, 1], treatment_on=[0, 0])


def test_mismatched_bins_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_rings(tmp_path / "x.h5", [make_traj(N=16), make_traj(N=32)])
