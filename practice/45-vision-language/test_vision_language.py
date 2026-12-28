"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
COSTS = json.loads((Path(__file__).parent / "expected.json").read_text())["costs"]


def smooth_picture(side=32, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(side), np.arange(side))
    waves = [np.sin(x * a + y * b + c) for a, b, c in rng.uniform(-0.5, 0.5, (4, 3))]
    return sum(waves) + 0.01 * rng.standard_normal((side, side))


def test_patchify():
    picture = np.arange(24).reshape(4, 6)
    grid = impl.patchify(picture, 2)
    assert grid.shape == (2, 3, 4)
    assert grid[0, 0].tolist() == [0, 1, 6, 7]
    assert grid[0, 2].tolist() == [4, 5, 10, 11]
    assert grid[1, 0].tolist() == [12, 13, 18, 19]


def test_projection_finds_the_direction_that_matters():
    rng = np.random.default_rng(1)
    direction = np.array([3.0, 0.0, 4.0]) / 5
    patches = 7 + rng.standard_normal((200, 1)) * direction + 0.01 * rng.standard_normal((200, 3))
    mean, rows = impl.fit_projection(patches, 1)
    assert mean == pytest.approx(patches.mean(axis=0))
    assert rows.shape == (1, 3)
    assert abs(rows[0] @ direction) == pytest.approx(1, abs=1e-3)


def test_projection_rows_are_perpendicular():
    patches = np.random.default_rng(2).standard_normal((100, 16))
    _, rows = impl.fit_projection(patches, 5)
    assert rows @ rows.T == pytest.approx(np.eye(5))


def test_embed():
    mean, rows = np.array([1.0, 1.0, 1.0]), np.array([[1.0, 0, 0], [0, 0, 1.0]])
    grid = np.array([[[1.0, 5, 1], [3, 5, 0]]])
    assert impl.embed(grid, mean, rows).tolist() == [[[0, 0], [2, -1]]]


def test_all_numbers_bring_the_picture_back():
    picture = smooth_picture()
    grid = impl.patchify(picture, 4)
    mean, rows = impl.fit_projection(grid.reshape(-1, 16), 16)
    assert impl.draw_again(impl.embed(grid, mean, rows), mean, rows, 4) == pytest.approx(picture)


def test_fewer_numbers_lose_more():
    picture = smooth_picture()
    grid = impl.patchify(picture, 8)
    errors = []
    for numbers in (1, 3, 8):
        mean, rows = impl.fit_projection(grid.reshape(-1, 64), numbers)
        errors.append(np.square(impl.draw_again(impl.embed(grid, mean, rows), mean, rows, 8) - picture).mean())
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.01 * picture.var()


def test_merge_average():
    tokens = np.arange(16.0).reshape(2, 4, 2)
    assert impl.merge_average(tokens).tolist() == [[[5, 6], [9, 10]]]


def test_merge_stack():
    tokens = np.arange(16).reshape(2, 4, 2)
    assert impl.merge_stack(tokens).tolist() == [[[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]]]


def test_stacking_keeps_what_averaging_mixes():
    one = np.zeros((2, 2, 1))
    other = np.zeros((2, 2, 1))
    one[0, 0], other[1, 1] = 1, 1
    assert (impl.merge_average(one) == impl.merge_average(other)).all()
    assert (impl.merge_stack(one) != impl.merge_stack(other)).any()


@pytest.mark.parametrize("case", COSTS, ids=lambda c: f"{c['side']} px, patch {c['patch']}, {c['views']}, merge {c['merge']}")
def test_cost_is_the_same_as_on_the_page(case):
    tile = None if case["views"] == "whole" else 96
    assert impl.cost(case["side"], case["patch"], case["merge"], tile, case["views"] == "both") == (case["tokens"], case["pairs"])


def test_splice():
    vectors = np.array([[1.0], [2], [3], [4], [5]])
    pictures = [np.array([[10.0], [11]]), np.array([[20.0]])]
    row, mask = impl.splice([7, 99, 8, 99, 9], vectors, pictures, 99)
    assert row.tolist() == [[1], [10], [11], [3], [20], [5]]
    assert mask.tolist() == [False, True, True, False, True, False]


def test_splice_without_pictures():
    row, mask = impl.splice([7, 8], np.array([[1.0], [2]]), [], 99)
    assert row.tolist() == [[1], [2]] and not mask.any()


@pytest.mark.parametrize("ids", [[7, 8], [99, 99]])
def test_splice_wants_one_place_for_each_picture(ids):
    with pytest.raises(ValueError):
        impl.splice(ids, np.zeros((2, 1)), [np.zeros((3, 1))], 99)
