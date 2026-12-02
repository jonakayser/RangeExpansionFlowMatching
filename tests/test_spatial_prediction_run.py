"""End-to-end run of the spatial_prediction simulator (skipped unless a checkout is available).

Set SPATIAL_PREDICTION_ROOT or place the checkout next to this repository.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from refm.data import load_rings
from refm.data.spatial_prediction import load_spatial_prediction

HERE = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SPATIAL_PREDICTION_ROOT", HERE.parent / "spatial_prediction"))
pytestmark = pytest.mark.skipif(not (REPO / "src/simulation/Simulation.py").is_file(),
                                reason="spatial_prediction checkout not found")


def test_full_grid_rings_match_stored_frames(tmp_path):
    rings, frames = tmp_path / "rings.h5", tmp_path / "frames.hdf5"
    cmd = [sys.executable, str(HERE / "scripts/run_spatial_prediction.py"), "--repo", str(REPO), "--n", "2",
           "--treatment", "full", "--delay", "20", "--set", "picture_size=64", "upscale_factor=4", "num_steps=40",
           "start_step=5", "num_save_steps=6", "colony_radius_low=8", "colony_radius_high=10", "neutral_growth=true",
           "--out-rings", str(rings), "--out-hdf5", str(frames)]
    subprocess.run(cmd, check=True, capture_output=True)
    full, _ = load_rings(rings)
    low = load_spatial_prediction(frames, cells_per_px=4)
    assert len(full) == len(low) == 2
    for a, b in zip(full, low):
        np.testing.assert_array_equal(a.time, b.time)
        np.testing.assert_array_equal(a.treatment_on, b.treatment_on)
        assert a.meta["attrs"]["random_seed"] == b.meta["attrs"]["random_seed"]
        assert a.treatment_on.any() and not a.treatment_on[0]
        # stored frames lose ~2 px of rim to the erosion after down-scaling (4 cells per px here)
        offset = a.radius.mean(axis=1) - b.radius.mean(axis=1)
        assert np.all((offset > 4) & (offset < 16))
