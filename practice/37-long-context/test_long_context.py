"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def masks_of(case):
    return [impl.layer_mask(case["length"], layer["window"], layer["stride"], case["shared"]) for layer in case["layers"]]


def test_full_mask():
    assert impl.layer_mask(3).tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_window_counts_the_token_itself():
    mask = impl.layer_mask(6, window=2)
    assert mask[5].tolist() == [False, False, False, False, True, True]
    assert mask[0].tolist() == [True, False, False, False, False, False]


def test_stride_skips_tokens():
    assert np.flatnonzero(impl.layer_mask(10, window=3, stride=2)[9]).tolist() == [5, 7, 9]


def test_shared_tokens_see_and_are_seen_but_never_ahead():
    mask = impl.layer_mask(8, window=1, shared=[3])
    assert np.flatnonzero(mask[3]).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(mask[:, 3]).tolist() == [3, 4, 5, 6, 7]
    assert np.flatnonzero(mask[6]).tolist() == [3, 6]


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: c["name"])
def test_same_numbers_as_the_page(case):
    masks = masks_of(case)
    assert sum(int(mask.sum()) for mask in masks) == case["looks"]
    last = impl.stops(masks, case["fact"])[-1]
    assert last == (np.inf if case["stops"] is None else case["stops"])
    assert impl.share_left(masks, case["fact"])[-1] == pytest.approx(case["share"], rel=1e-9)


def test_stops_read_the_values_from_before_the_layer():
    assert impl.stops([impl.layer_mask(5, window=2)], 0).tolist() == [0, 1, np.inf, np.inf, np.inf]


def test_nothing_travels_backwards():
    assert impl.stops([impl.layer_mask(4)] * 3, 2).tolist() == [np.inf, np.inf, 0, 1]


def test_attend_ignores_what_the_mask_hides():
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(3, 6, 4))
    mask = impl.layer_mask(6, window=3)
    before = impl.attend(q, k, v, mask)
    assert before.shape == (6, 4)
    np.testing.assert_allclose(before[0], v[0])  # the first token sees only itself
    k[0], v[0] = 99, 99
    np.testing.assert_allclose(impl.attend(q, k, v, mask)[3:], before[3:])


def test_attend_survives_large_scores():
    out = impl.attend(np.array([[1000.0]]), np.array([[1000.0], [0.0]]), np.array([[1.0], [2.0]]), np.array([[True, True]]))
    np.testing.assert_allclose(out, [[1.0]])


@pytest.mark.parametrize("window", [1, 3, 8, 50])
def test_rolling_cache_equals_the_mask(window):
    rng = np.random.default_rng(window)
    q, k = rng.normal(size=(2, 20, 4))
    v = rng.normal(size=(20, 5))
    cache = impl.RollingCache(window, 4, 5)
    out = np.array([cache.step(*token) for token in zip(q, k, v)])
    np.testing.assert_allclose(out, impl.attend(q, k, v, impl.layer_mask(20, window)))
    assert len(cache.keys) == window


def test_cache_bytes():
    assert impl.cache_bytes(131072, [None] * 32) == 16 * 1024**3
    assert impl.cache_bytes(131072, [None] * 8 + [4096] * 24) == 4.375 * 1024**3
    assert impl.cache_bytes(100, [4096]) == impl.cache_bytes(100, [None])
