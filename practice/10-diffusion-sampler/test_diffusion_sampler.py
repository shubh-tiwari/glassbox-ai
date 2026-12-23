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
START = np.array(EXPECTED["start"])


def anywhere(x, t):
    return impl.velocity(x, t, BLOBS, SIGMA)


def prompted(x, t):
    return impl.velocity(x, t, [[*BLOBS[EXPECTED["prompt_blob"]][:2], 1]], SIGMA)


def noise(count):
    return np.random.default_rng(0).normal(size=(count, 2))


@pytest.mark.parametrize("run", EXPECTED["runs"], ids=lambda r: f'{r["method"]} steps={r["steps"]} scale={r["scale"]}')
def test_end_points_match_the_visualizer(run):
    field = anywhere if run["scale"] is None else impl.guided(anywhere, prompted, run["scale"])
    end = getattr(impl, run["method"])(field, START, run["steps"])
    assert end == pytest.approx(np.array(run["end"]), abs=1e-7)


def test_one_big_step_lands_everything_in_the_middle():
    # from pure noise the best guess is the average of all data, which here is no real data point at all
    assert impl.euler(anywhere, noise(50), 1) == pytest.approx(np.zeros((50, 2)), abs=1e-9)


def test_heun_beats_euler_for_the_same_number_of_evaluations():
    x = noise(300)
    best = impl.heun(anywhere, x, 200)

    def error(end):
        return np.sqrt(((end - best) ** 2).sum(axis=1).mean())

    assert error(impl.heun(anywhere, x, 5)) < error(impl.euler(anywhere, x, 10)) / 2


def test_guidance_scale_zero_ignores_the_prompt_and_one_follows_it():
    assert impl.guided(anywhere, prompted, 0)(START, 0.5) == pytest.approx(anywhere(START, 0.5))
    assert impl.guided(anywhere, prompted, 1)(START, 0.5) == pytest.approx(prompted(START, 0.5))


def test_landed_share():
    points = np.array([[-1.6, -1.6], [0.0, 0.0], [1.6, 1.7], [9.0, 9.0]])
    assert impl.landed_share(points, BLOBS, 0.5) == 0.5
