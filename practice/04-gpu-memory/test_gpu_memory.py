"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
MODELS = {m["name"]: m for m in EXPECTED["models"]}
SHAPE = ("vocab", "hidden", "layers", "heads", "kv_heads", "head_dim", "mlp")


@pytest.mark.parametrize("model", EXPECTED["models"], ids=lambda m: m["name"])
def test_parameter_count_matches_the_published_model(model):
    assert impl.transformer_params(**{key: model[key] for key in SHAPE}) == model["params"]


def test_weight_bytes():
    assert impl.weight_bytes(8_000_000_000, 16) == 16_000_000_000
    assert impl.weight_bytes(8_000_000_000, 4) == 4_000_000_000


def test_kv_cache_of_an_8b_shape_at_full_context_is_one_gib():
    assert impl.kv_bytes_per_request(layers=32, kv_heads=8, head_dim=128, tokens=8192) == 2**30


def test_grouped_query_attention_shrinks_the_cache_not_the_weights_much():
    full = impl.kv_bytes_per_request(32, 32, 128, 4096)
    grouped = impl.kv_bytes_per_request(32, 8, 128, 4096)
    assert full == 4 * grouped


@pytest.mark.parametrize("case", EXPECTED["budgets"], ids=lambda c: f'{c["model"]} {c["gpu_gib"]}GiB {c["weight_bits"]}bit {c["tokens"]}tok')
def test_budget_matches_the_visualizer(case):
    model = MODELS[case["model"]]
    weights = impl.weight_bytes(model["params"], case["weight_bits"])
    kv = impl.kv_bytes_per_request(model["layers"], model["kv_heads"], model["head_dim"], case["tokens"])
    assert weights == case["weight_bytes"]
    assert kv == case["kv_bytes_per_request"]
    gpu = case["gpu_gib"] * impl.GIB
    assert impl.max_requests(gpu, weights, kv, case["reserve_fraction"] * gpu) == case["max_requests"]


def test_a_model_that_does_not_fit_serves_nobody():
    assert impl.max_requests(gpu_bytes=24 * impl.GIB, weights=30 * impl.GIB, kv_per_request=impl.GIB) == 0


def test_requests_are_whole():
    assert impl.max_requests(gpu_bytes=10 * impl.GIB, weights=4 * impl.GIB, kv_per_request=2.5 * impl.GIB) == 2
