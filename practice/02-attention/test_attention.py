"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
SMALL = EXPECTED["small"]
Q, K, V = (np.array(SMALL[name]) for name in ("q", "k", "v"))


def test_softmax_rows_sum_to_one():
    probs = impl.softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert probs.sum(axis=-1) == pytest.approx([1, 1])
    assert probs[1] == pytest.approx([1 / 3] * 3)


def test_softmax_survives_large_scores():
    probs = impl.softmax(np.array([[1000.0, 1001.0]]))
    assert np.isfinite(probs).all()
    assert probs[0, 1] == pytest.approx(1 / (1 + np.exp(-1)))


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
def test_matches_the_visualizer(causal):
    weights, output = impl.attention(Q, K, V, causal=causal)
    key = "causal" if causal else "full"
    assert weights == pytest.approx(np.array(SMALL[f"weights_{key}"]), abs=1e-9)
    assert output == pytest.approx(np.array(SMALL[f"output_{key}"]), abs=1e-9)


def test_causal_mask_hides_the_future():
    weights, _ = impl.attention(Q, K, V, causal=True)
    assert np.triu(weights, 1) == pytest.approx(0)
    assert weights[0, 0] == pytest.approx(1)  # the first token can only look at itself


def test_a_later_token_cannot_change_an_earlier_output():
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(5, 8)) for _ in range(3))
    _, before = impl.attention(q, k, v, causal=True)
    k[4] += 10
    v[4] -= 10
    _, after = impl.attention(q, k, v, causal=True)
    assert after[:4] == pytest.approx(before[:4])


def test_scores_are_divided_by_sqrt_of_the_width():
    q = np.array([[4.0, 0, 0, 0]])
    k = np.array([[1.0, 0, 0, 0]])
    two_tokens_q = np.vstack([q, q])
    two_tokens_k = np.vstack([k, np.zeros((1, 4))])
    weights, _ = impl.attention(two_tokens_q, two_tokens_k, np.eye(2), causal=False)
    # scores are 4 ÷ √4 = 2 and 0, so the weights are softmax([2, 0])
    assert weights[0, 0] == pytest.approx(1 / (1 + np.exp(-2)))


def test_previous_token_head_matches_the_visualizer():
    case = EXPECTED["previous_token"]
    q, k = impl.previous_token_head(case["tokens"], case["strength"], case["dim"])
    weights, _ = impl.attention(q, k, np.eye(case["tokens"]), causal=True)
    assert weights == pytest.approx(np.array(case["weights"]), abs=1e-9)


def test_previous_token_head_gets_sharper_with_strength():
    def on_previous(strength):
        q, k = impl.previous_token_head(6, strength)
        weights, _ = impl.attention(q, k, np.eye(6), causal=True)
        return weights[5, 4]

    assert on_previous(2) < on_previous(6) < on_previous(20)
    assert on_previous(20) > 0.99
