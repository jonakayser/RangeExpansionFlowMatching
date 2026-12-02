"""Lattice simulation port: behaviour that does not need the original checkout."""
import h5py
import numpy as np
import pytest

from refm.data.spatial_prediction import load_spatial_prediction
from refm.sim.lattice import DEFAULT_PARAMS, LatticeColony, seed_for_run, simulate, write_spatial_prediction

SMALL = dict(DEFAULT_PARAMS, picture_size=32, upscale_factor=4, num_steps=24, start_step=3, num_save_steps=5,
             colony_radius_low=5, colony_radius_high=6, treatment_strategy="full", treatment_delay=12)


def test_reproducible_and_seed_dependent():
    a = simulate(SMALL, 11, ring_steps=None)
    b = simulate(SMALL, 11, ring_steps=None)
    c = simulate(SMALL, 12, ring_steps=None)
    assert np.array_equal(a.data["colony"], b.data["colony"])
    assert not np.array_equal(a.data["colony"], c.data["colony"])


def test_shapes_and_rings():
    res = simulate(SMALL, 3, ring_steps="all", n_bins=128)
    d = res.data
    assert d["colony"].shape == (5, 3, 32, 32)
    assert len(d["sizes"]) == len(d["treatment_plan"]) == 24
    tr = res.full_rings
    assert tr.n_frames == 24 and tr.n_bins == 128
    np.testing.assert_array_equal(tr.time, np.arange(24))
    # ring at step s carries the treatment of step s + 1, i.e. plan[s]
    np.testing.assert_array_equal(tr.treatment_on, np.asarray(d["treatment_plan"], bool))
    assert np.all(np.diff(tr.radius.mean(axis=1)) >= -1e-3)  # cells never disappear


def test_treatment_stops_sensitive_growth():
    p = dict(SMALL, mixing_ratio_low=1.0, mixing_ratio_high=1.0, num_steps=30, treatment_delay=10)
    res = simulate(p, 5, ring_steps=None, keep_final=True)
    sizes = res.data["sizes"]
    treat_from = res.data["save_steps"][int(np.argmin(np.abs(np.asarray(res.data["save_steps"]) - 10)))]
    assert sizes[-1] == sizes[treat_from]  # all-sensitive colony stops once treated
    assert sizes[treat_from] > sizes[0]


def test_restart_replicates():
    col = LatticeColony.new(SMALL, 7)
    for _ in range(8):
        col.run_step()
    a, b, c = col.restart(100), col.restart(100), col.restart(101)
    for x in (a, b, c):
        for _ in range(8):
            x.run_step()
    assert np.array_equal(a.colony, b.colony)
    assert not np.array_equal(a.colony, c.colony)
    assert col.step == 8 and a.step == 16  # the original is untouched
    assert np.count_nonzero(a.colony) > np.count_nonzero(col.colony)


def test_seed_for_run():
    assert seed_for_run(353) == 43531  # start 4, run_id 353, colony 1


def test_export_matches_reader(tmp_path):
    runs = [simulate(SMALL, s, ring_steps=None).data for s in (1, 2, 3)]
    path = tmp_path / "lattice.hdf5"
    write_spatial_prediction(path, runs[:2], runs[2:], params=SMALL)
    with h5py.File(path) as f:
        assert sorted(f) == ["lattice_train", "lattice_valid"]
        g = f["lattice_train/colony_0_0"]
        assert g["colony"].dtype == np.uint8 and g["colony"].shape == (5, 3, 32, 32)
        assert g.attrs["random_seed"] == 1
        assert f.attrs["picture size"] in (b"32", "32")
    trajs = load_spatial_prediction(path, cells_per_px=4)
    assert [t.meta["split"] for t in trajs] == ["train", "train", "valid"]
    np.testing.assert_array_equal(trajs[0].time, runs[0]["save_steps"])


def test_nutrients_not_supported():
    with pytest.raises(NotImplementedError):
        LatticeColony.new(dict(SMALL, nutrient_threshold=1.0), 1)
