"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))

MODELS = json.loads((Path(__file__).parent / "expected.json").read_text())["models"]
TINY = dict(hidden=8, layers=2, heads=2, kv_heads=1, head_dim=4, mlp=16, vocab=10, tied=False, qk_norm=False, experts=1, active=1)


def test_shapes_of_a_tiny_model():
    shapes = impl.tensor_shapes(TINY)
    assert shapes["embed"] == shapes["output"] == (10, 8)
    assert shapes["layers.1.attn.q"] == (8, 8) and shapes["layers.1.attn.k"] == (4, 8)
    assert shapes["layers.0.mlp.down"] == (8, 16)
    assert len(shapes) == 3 + 2 * 9


def test_count_by_hand():
    assert impl.count({"a": (3, 4), "b": (5,)}) == 17
    # attention 64 + 32 + 32 + 64, mlp 3 x 128, norms 16; two layers; two tables of 80; a final norm of 8
    assert impl.count(impl.tensor_shapes(TINY)) == 2 * (192 + 384 + 16) + 160 + 8


def test_tying_drops_the_output_layer():
    assert "output" not in impl.tensor_shapes({**TINY, "tied": True})


def test_experts_replace_the_mlp():
    shapes = impl.tensor_shapes({**TINY, "experts": 4, "active": 2})
    assert shapes["layers.0.router"] == (4, 8)
    assert shapes["layers.1.experts.3.up"] == (16, 8)
    assert not any(".mlp." in name for name in shapes)


@pytest.mark.parametrize("model", MODELS, ids=[m["name"] for m in MODELS])
def test_real_models_match_their_released_files(model):
    # A file may store the shared table of a tied model twice, so count it that way here.
    config = {**model["config"], "tied": False}
    assert impl.count(impl.tensor_shapes(config)) == model["published"]


@pytest.mark.parametrize("model", MODELS, ids=[m["name"] for m in MODELS])
def test_parts(model):
    parts = impl.by_part(impl.tensor_shapes(model["config"]))
    assert parts == model["parts"]
    assert sum(parts.values()) == impl.count(impl.tensor_shapes(model["config"]))


@pytest.mark.parametrize("model", MODELS, ids=[m["name"] for m in MODELS])
def test_used_per_token(model):
    assert impl.used_per_token(model["config"]) == model["used"]


def test_widest_model():
    base = {**MODELS[1]["config"], "layers": 4}
    width = impl.widest_model(base, 1_000_000_000)
    size = lambda h: impl.count(impl.tensor_shapes({**base, "hidden": h, "heads": h // 128, "kv_heads": min(8, h // 128), "mlp": 3 * h}))
    assert width % 128 == 0 and size(width) <= 1_000_000_000 < size(width + 128)
    assert impl.widest_model(base, 1000) == 0
