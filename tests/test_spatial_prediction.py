"""Reader for the spatial_prediction HDF5 layout, tested on a synthetic file in that layout."""
import h5py
import numpy as np
import pytest

from refm.data.spatial_prediction import (
    frame_treatment,
    labels_from_onehot,
    load_spatial_prediction,
)

SIZE = 128


def onehot_disk(radius, sector=(1.0, 1.6)):
    c = (SIZE - 1) / 2
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = np.hypot(yy - c, xx - c)
    th = np.mod(np.arctan2(yy - c, xx - c), 2 * np.pi)
    lab = np.zeros((SIZE, SIZE), np.int64)
    lab[r <= radius] = 1
    lab[(r <= radius) & (th >= sector[0]) & (th < sector[1])] = 2
    return np.stack([(lab == k) for k in range(3)]).astype(np.uint8)


def write_file(path, colonies, file_attrs=None):
    with h5py.File(path, "w") as f:
        for k, v in (file_attrs or {"picture size": b"128", "treatment_strategy": "full"}).items():
            f.attrs[k] = v
        for split in ("train", "valid"):
            grp = f.create_group(f"sim_{split}")
            for i, (radii, steps, plan) in enumerate(colonies[split]):
                g = grp.create_group(f"colony_0_{i}")
                g.create_dataset("colony", data=np.stack([onehot_disk(r) for r in radii]), compression="lzf")
                g.create_dataset("save_steps", data=np.asarray(steps, np.int32))
                g.create_dataset("treatment_plan", data=np.asarray(plan, np.int32))
                g.create_dataset("sizes", data=np.zeros(len(plan), np.int32))
                g.attrs["colony_radius"] = 20.5
                g.attrs["proliferation_rate_sensitive"] = np.float64(0.3)
                g.attrs["random_seed"] = np.int64(1234)


@pytest.fixture
def sp_file(tmp_path):
    plan = [0] * 20 + [1] * 21  # treatment from step 20 on
    colonies = {
        "train": [([20, 25, 30, 35], [12, 16, 20, 30], plan), ([22, 24, 26], [12, 14, 16], [0] * 41)],
        "valid": [([21, 26, 31], [12, 20, 40], plan)],
    }
    path = tmp_path / "sp.hdf5"
    write_file(path, colonies)
    return path


def test_load_all_colonies(sp_file):
    trajs = load_spatial_prediction(sp_file, n_bins=128)
    assert len(trajs) == 3
    assert [t.meta["split"] for t in trajs] == ["train", "train", "valid"]
    t = trajs[0]
    assert t.ring.shape == (4, 2, 128)
    np.testing.assert_array_equal(t.time, [12, 16, 20, 30])
    # radius in simulated cells: 16 per pixel
    np.testing.assert_allclose(t.radius.mean(axis=1) / 16, [20, 25, 30, 35], atol=0.1)
    # sector of 0.6 rad survives as resistant fraction
    width = t.fraction.sum(axis=1) * 2 * np.pi / 128
    np.testing.assert_allclose(width, 0.6, atol=0.08)
    assert t.meta["attrs"]["colony_radius"] == 20.5
    assert t.meta["attrs"]["random_seed"] == 1234
    assert t.meta["file_attrs"]["picture size"] == "128"
    assert len(t.meta["treatment_plan"]) == 41


def test_treatment_alignment(sp_file):
    t = load_spatial_prediction(sp_file, n_bins=64, splits=("train",), limit=1)[0]
    # plan[s] is the treatment applied after the frame at step s
    np.testing.assert_array_equal(t.treatment_on, [False, False, True, True])
    np.testing.assert_allclose(t.time_since_treatment, [np.nan, np.nan, 0, 10])


def test_splits_and_limit(sp_file):
    assert len(load_spatial_prediction(sp_file, n_bins=64, splits=("valid",))) == 1
    assert len(load_spatial_prediction(sp_file, n_bins=64, limit=2)) == 2


def test_default_bins_one_per_edge_pixel(sp_file):
    t = load_spatial_prediction(sp_file, limit=1)[0]
    assert t.n_bins == 448  # ceil(2*pi*64 / 64) * 64


def test_frame_treatment_clips_last_step():
    np.testing.assert_array_equal(frame_treatment([0, 0, 1], [0, 2, 5]), [False, True, True])


def test_labels_from_onehot_rejects_bad_input():
    with pytest.raises(ValueError):
        labels_from_onehot(np.zeros((2, 2, 4, 4)))
    bad = np.zeros((1, 3, 2, 2), np.uint8)
    bad[0, 1, 0, 0] = bad[0, 2, 0, 0] = 1
    with pytest.raises(ValueError):
        labels_from_onehot(bad)
