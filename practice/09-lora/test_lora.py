"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
SHAPE = ("hidden", "layers", "heads", "kv_heads", "head_dim")


def test_adapter_size():
    assert impl.lora_params(4096, 4096, 8) == 65_536


@pytest.mark.parametrize("case", EXPECTED["models"], ids=lambda c: f'{c["name"]} r={c["rank"]} {"".join(c["targets"])}')
def test_model_adapter_size_matches_the_visualizer(case):
    assert impl.lora_for_model(**{k: case[k] for k in SHAPE}, rank=case["rank"], targets=case["targets"]) == case["trainable"]


@pytest.mark.parametrize("case", EXPECTED["updates"], ids=lambda c: f'decay={c["decay"]}')
def test_low_rank_error_matches_the_visualizer(case):
    delta = np.array(case["delta"])
    for rank, want in enumerate(case["errors"], start=1):
        b, a = impl.factor(delta, rank)
        assert b.shape == (8, rank) and a.shape == (rank, 8)
        assert impl.relative_error(delta, b @ a) == pytest.approx(want, abs=1e-6)


def layer():
    rng = np.random.default_rng(0)
    return impl.LoRALinear(rng.normal(size=(6, 10)), rank=2, alpha=4), rng


def test_a_new_adapter_changes_nothing():
    lora, rng = layer()
    x = rng.normal(size=(3, 10))
    assert lora.forward(x) == pytest.approx(x @ lora.weight.T)


def test_merging_gives_the_same_output():
    lora, rng = layer()
    lora.b = rng.normal(size=lora.b.shape)
    x = rng.normal(size=(3, 10))
    assert lora.forward(x) == pytest.approx(x @ lora.merged().T)
    assert lora.forward(x) != pytest.approx(x @ lora.weight.T)


def test_the_change_never_exceeds_its_rank():
    lora, rng = layer()
    lora.b = rng.normal(size=lora.b.shape)
    assert np.linalg.matrix_rank(lora.merged() - lora.weight) == 2
