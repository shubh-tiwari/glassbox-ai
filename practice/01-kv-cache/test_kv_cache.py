"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


@pytest.mark.parametrize("case", EXPECTED["vectors"], ids=lambda c: f'{c["precision"]} D={c["head_dim"]}')
def test_bytes_per_vector(case):
    assert impl.bytes_per_vector(case["head_dim"], case["precision"]) == case["bytes"]


@pytest.mark.parametrize("case", EXPECTED["sizes"], ids=lambda c: c["name"])
def test_cache_size_matches_the_visualizer(case):
    got = impl.kv_cache_bytes(case["layers"], case["kv_heads"], case["head_dim"], case["tokens"], case["batch"], case["precision"])
    assert got == case["bytes"]


def test_int4_is_not_four_times_smaller_than_fp16():
    fp16 = impl.bytes_per_vector(128, "FP16")
    int4 = impl.bytes_per_vector(128, "INT4")
    assert fp16 / int4 == pytest.approx(3.2)  # scales and zero points cost 25% extra


TOKENS, DIM = 12, 16


def sequence():
    return np.random.default_rng(1).normal(size=(TOKENS, DIM))


def test_cached_step_equals_full_recompute():
    x = sequence()
    layer = impl.TinyAttention(DIM, seed=0)
    cache = {}
    for t in range(TOKENS):
        cached = layer.step(x[t], cache)
        full = layer.forward_full(x[: t + 1])[-1]
        np.testing.assert_allclose(cached, full, rtol=1e-10, atol=1e-12)
        assert cache["k"].shape == (t + 1, DIM)
        assert cache["v"].shape == (t + 1, DIM)


def test_cache_turns_quadratic_work_into_linear():
    x = sequence()
    without = impl.TinyAttention(DIM, seed=0)
    for t in range(TOKENS):
        without.forward_full(x[: t + 1])  # every step redoes all earlier tokens
    assert without.projections == TOKENS * (TOKENS + 1) // 2  # 78

    with_cache = impl.TinyAttention(DIM, seed=0)
    cache = {}
    for t in range(TOKENS):
        with_cache.step(x[t], cache)
    assert with_cache.projections == TOKENS  # 12
