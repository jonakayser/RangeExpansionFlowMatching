import numpy as np
import pytest

from refm.labels import RESISTANT, SENSITIVE
from refm.sim import EdenParams, EdenSimulation


def test_reproducible():
    p = EdenParams(r0=10, p_resistant=0.2, r_max=80)
    a = EdenSimulation(p, seed=3)
    b = EdenSimulation(p, seed=3)
    a.run_until(20)
    b.run_until(20)
    np.testing.assert_array_equal(a.labels, b.labels)
    c = EdenSimulation(p, seed=4)
    c.run_until(20)
    assert not np.array_equal(a.labels, c.labels)


def test_random_buffer_refill():
    # a tiny buffer forces thousands of refills; runs must stay reproducible and valid
    # (the random stream, hence the colony, depends on the buffer size by design)
    p = EdenParams(r0=10, p_resistant=0.2, r_max=80)
    a = EdenSimulation(p, seed=3, random_buffer=37)
    a.run_until(20)
    b = EdenSimulation(p, seed=3, random_buffer=37)
    b.run_until(20)
    np.testing.assert_array_equal(a.labels, b.labels)
    ref = EdenSimulation(p, seed=3)
    ref.run_until(20)
    n_a, n_ref = (a.labels != 0).sum(), (ref.labels != 0).sum()
    assert abs(n_a - n_ref) / n_ref < 0.05  # same growth speed


def test_cells_never_disappear_or_switch():
    p = EdenParams(r0=10, p_resistant=0.3, r_max=80)
    sim = EdenSimulation(p, seed=0)
    prev = sim.labels
    for t in (5, 10, 20):
        sim.run_until(t)
        cur = sim.labels
        occupied = prev != 0
        np.testing.assert_array_equal(cur[occupied], prev[occupied])
        assert (cur != 0).sum() > occupied.sum()
        prev = cur


def test_no_resistant_without_inoculum():
    sim = EdenSimulation(EdenParams(r0=10, p_resistant=0.0, r_max=60), seed=0)
    sim.run_until(30)
    assert sim.counts()["resistant"] == 0


def test_treatment_freezes_sensitive():
    p = EdenParams(r0=10, p_resistant=0.2, r_max=150, t_treatment=10.0)
    sim = EdenSimulation(p, seed=1)
    sim.run_until(10.0)
    assert sim.treated
    n_s = sim.counts()["sensitive"]
    n_r = sim.counts()["resistant"]
    sim.run_until(30.0)
    assert sim.counts()["sensitive"] == n_s
    assert sim.counts()["resistant"] > n_r


def test_fully_sensitive_colony_freezes_under_treatment():
    p = EdenParams(r0=10, p_resistant=0.0, r_max=100, t_treatment=5.0)
    sim = EdenSimulation(p, seed=1)
    sim.run_until(50.0)
    assert sim.frozen and sim.t == 50.0


def test_stops_at_r_max_and_stays_in_lattice():
    sim = EdenSimulation(EdenParams(r0=5, r_max=40), seed=0)
    sim.run_until(1e6)
    assert sim.reached_r_max
    assert 40 <= sim.max_radius < 42
    lab = sim.labels
    assert not lab[0].any() and not lab[-1].any() and not lab[:, 0].any() and not lab[:, -1].any()


def test_roughly_circular():
    from refm.rings import extract_ring

    sim = EdenSimulation(EdenParams(r0=10, r_max=160), seed=0)
    sim.run_until(80)
    ring = extract_ring(sim.labels, sim.center, 256)
    assert ring.radius.std() / ring.radius.mean() < 0.05


def test_inoculum_composition():
    sim = EdenSimulation(EdenParams(r0=40, p_resistant=0.25, r_max=60), seed=0)
    c = sim.counts()
    assert c["resistant"] / (c["resistant"] + c["sensitive"]) == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "kw", [dict(neighborhood=6), dict(p_resistant=1.5), dict(r0=50, r_max=40), dict(rate_sensitive=-1)]
)
def test_param_validation(kw):
    with pytest.raises(ValueError):
        EdenParams(**kw)


def test_rates():
    p = EdenParams(rate_sensitive=1.0, rate_resistant=0.9, rate_sensitive_treated=0.1)
    np.testing.assert_allclose(p.rates(False), [0, 1.0, 0.9])
    np.testing.assert_allclose(p.rates(True), [0, 0.1, 0.9])
    assert SENSITIVE == 1 and RESISTANT == 2  # kernel relies on these codes
