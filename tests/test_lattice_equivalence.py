"""The port in refm.sim.lattice must reproduce spatial_prediction's Simulation draw for draw.

Skipped unless a spatial_prediction checkout is available (SPATIAL_PREDICTION_ROOT, or next to this repo).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from refm.sim.lattice import DEFAULT_PARAMS, seed_for_run, simulate

HERE = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SPATIAL_PREDICTION_ROOT", HERE.parent / "spatial_prediction"))
pytestmark = pytest.mark.skipif(not (REPO / "src/simulation/Simulation.py").is_file(),
                                reason="spatial_prediction checkout not found")

KEYS = ["colony", "treatment_plan", "sizes", "save_steps", "resistant_number", "sensitive_number", "mixing_ratio",
        "colony_radius", "proliferation_rate_sensitive", "proliferation_rate_resistant"]
NORMAL = dict(upscale=False, num_steps=161, start_step=12, num_save_steps=15)
UPSCALED = dict(upscale=True, upscale_factor=8, picture_size=64, colony_radius_low=6, colony_radius_high=7,
                num_steps=40, start_step=5, num_save_steps=6, treatment_delay=20)
CASES = {
    "random treatment": dict(NORMAL, run_id=7, treatment_delay=80, treatment_strategy="random"),
    "full treatment": dict(NORMAL, run_id=8, treatment_delay=90, treatment_strategy="full"),
    "start_stop": dict(NORMAL, run_id=12, treatment_delay=60, treatment_stop=110, treatment_strategy="start_stop"),
    "neutral, edge resistant only": dict(NORMAL, run_id=15, treatment_delay=75, treatment_strategy="full", neutral_growth=True,
                                         front_resistant_only=True),
    "mutations, death, yeast_like": dict(upscale=False, run_id=10, num_steps=80, start_step=5, num_save_steps=8,
                                         treatment_delay=40, treatment_strategy="full", random_mutations=True,
                                         random_death=True, yeast_like=True, mutation_on_proliferation=True,
                                         mutation_rate=0.01, death_rate=0.02),
    "upscaled x8, random": dict(UPSCALED, run_id=14, treatment_strategy="random"),
    "upscaled x8, full": dict(UPSCALED, run_id=11, treatment_strategy="full"),
}


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    import PIL.Image as Image

    cwd = os.getcwd()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    original = Image.fromarray

    def fromarray(obj, *a, **k):  # Pillow >= 11 rejects int64 images (values 0..2)
        if isinstance(obj, np.ndarray) and obj.dtype == np.int64:
            obj = obj.astype(np.int32)
        return original(obj, *a, **k)

    Image.fromarray = fromarray
    import src.Helper as Helper
    import src.simulation.Simulation as Sim

    yield Helper, Sim
    Image.fromarray = original
    os.chdir(cwd)


@pytest.mark.parametrize("case", CASES)
def test_port_identical_to_original(case, reference):
    Helper, Sim = reference
    params = Helper.load_yaml_config(str(REPO / "config/simulation.yaml"))["simulation"]
    params.update(check_seeds=False, cores=1, train_split=1.0, run_number=0, sim_iterations=1, make_gif=False,
                  single_cell=False, random_mutations=False, random_death=False, yeast_like=False,
                  mutation_on_proliferation=False)
    params.update(CASES[case])
    sim = Sim.Simulation(params)
    expected = sim._simulation([1, 0])[0][0]

    ours = simulate({k: v for k, v in params.items() if k in DEFAULT_PARAMS or k == "treatment_delay"},
                    seed_for_run(params["run_id"]), ring_steps=None, keep_final=True)
    for key in KEYS:
        assert np.array_equal(np.asarray(ours.data[key]), np.asarray(expected[key])), key
    assert ours.data["random_seeds"] == expected["random_seeds"]
    assert ours.final.rng.bit_generator.state == sim.rng.bit_generator.state, "different random draws"
    assert np.array_equal(ours.final.colony, sim.colony)
