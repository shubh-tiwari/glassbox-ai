"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
BLOBS, SIGMA = EXPECTED["blobs"], EXPECTED["sigma"]


def test_examples_match_the_visualizer():
    random = impl.seeded_random(5)
    for want in EXPECTED["examples_seed_5"]:
        x, t, target = impl.make_example(random, BLOBS, SIGMA)
        assert (x, t, target) == pytest.approx((want["x"], want["t"], want["target"]), abs=1e-8)
        assert list(impl.cell(x, t)) == want["cell"]


@pytest.mark.parametrize("run", EXPECTED["training"], ids=lambda r: f'{r["examples"]} examples')
def test_training_matches_the_visualizer(run):
    table = impl.train(run["examples"], run["learning_rate"], BLOBS, SIGMA, run["seed"])
    assert impl.mean_loss(table, BLOBS, SIGMA, EXPECTED["eval_count"], EXPECTED["eval_seed"]) == pytest.approx(run["loss"], abs=1e-6)
    points = impl.sample(table, 5, EXPECTED["sample_steps"], EXPECTED["sample_seed"])
    assert points == pytest.approx(run["first_samples"], abs=1e-6)


def test_an_untrained_model_returns_its_noise():
    table = impl.train(0, 0.1, BLOBS, SIGMA, 1)
    random = impl.seeded_random(7)
    assert impl.sample(table, 5, 20, 7) == pytest.approx([impl.gaussian(random) for _ in range(5)])


def test_a_trained_model_generates_the_data():
    table = impl.train(40_000, 0.1, BLOBS, SIGMA, 1)
    points = np.array(impl.sample(table, 500, 20, 7))
    near = np.abs(points[:, None] - np.array(BLOBS)[:, 0]).min(axis=1) < 3 * SIGMA
    assert near.mean() > 0.85
    assert 0.6 < (points < 0).mean() < 0.85  # 70% of the data is in the left blob


def test_the_loss_levels_off_well_above_zero():
    table = impl.train(40_000, 0.1, BLOBS, SIGMA, 1)
    assert 1.7 < impl.mean_loss(table, BLOBS, SIGMA, 2000, 99) < 2.1
