"""End-to-end run of the dataset, training, calibration and export scripts at toy size."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, cwd=ROOT)


def test_pipeline_scripts(tmp_path):
    data, model, review = tmp_path / "data", tmp_path / "model", tmp_path / "review.json"
    run(ROOT / "scripts/generate_lattice_dataset.py", "--out", data, "--n", "4", "--valid-fraction", "0.5",
        "--n-bins", "128", "--set", "picture_size=48", "upscale_factor=4", "num_steps=50", "colony_radius_low=6",
        "colony_radius_high=8", "start_step=5", "num_save_steps=6", "neutral_growth=true")
    assert (data / "rings_full.h5").exists() and (data / "frames_sp.hdf5").exists()
    run(ROOT / "scripts/train_flow.py", "--data", data, "--out", model, "--n-bins", "32", "--width", "16",
        "--mults", "1", "2", "--steps", "10", "--warmup", "2", "--log-every", "5", "--eval-every", "10",
        "--threads", "1")
    run(ROOT / "scripts/calibrate.py", "--data", data, "--model", model, "--colonies", "1", "--members", "3",
        "--start", "16", "--treat-from", "24", "--t-end", "40", "--dt", "4", "--euler-steps", "2", "--workers", "1",
        "--n-bins-sim", "128")
    run(ROOT / "scripts/export_review.py", "--data", data, "--model", model, "--out", review, "--n-bins", "32",
        "--viewer", "2")
    out = json.loads(review.read_text())  # strict JSON (no NaN)
    assert out["dataset"]["n"] == 4 and len(out["viewer"]) == 2
    assert out["training"]["history"]["step"]
    assert "calibrations" in out
