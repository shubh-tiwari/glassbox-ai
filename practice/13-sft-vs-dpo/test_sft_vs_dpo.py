"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
START = np.log(np.array(EXPECTED["start"]))
EXAMPLES = np.array(EXPECTED["examples"])


def dpo(scores, steps, pairs, agreement=0.9, beta=0.5):
    reference, loss = scores.copy(), 0.0
    for _ in range(steps):
        scores, loss = impl.dpo_step(scores, reference, pairs, agreement, beta, 1.0)
    return scores, loss


def sft(scores, steps):
    loss = 0.0
    for _ in range(steps):
        scores, loss = impl.sft_step(scores, EXAMPLES, 1.0)
    return scores, loss


@pytest.mark.parametrize("run", EXPECTED["runs"], ids=lambda r: r["name"])
def test_training_matches_the_visualizer(run):
    scores, loss = START, 0.0
    if run["sft_steps"]:
        scores, loss = sft(scores, run["sft_steps"])
    if run["dpo_steps"]:
        scores, loss = dpo(scores, run["dpo_steps"], run["pairs"], run["agreement"], run["beta"])
    p = impl.softmax(scores)
    assert p == pytest.approx(np.array(run["probabilities"]), abs=1e-9)
    assert loss == pytest.approx(run["last_loss"], abs=1e-9)
    assert impl.kl(p, np.array(EXPECTED["start"])) == pytest.approx(run["kl"], abs=1e-9)


def test_sft_ends_up_copying_the_demonstrations():
    assert impl.softmax(sft(START, 3000)[0]) == pytest.approx(EXAMPLES, abs=1e-3)


def test_the_margin_starts_at_zero():
    assert impl.dpo_margin(START, START, 0, 3, 0.5) == 0


def test_the_first_dpo_loss_is_log_two():
    assert impl.dpo_step(START, START, [[0, 3]], 0.9, 0.5, 1.0)[1] == pytest.approx(np.log(2))


def test_dpo_leaves_the_scores_of_unmentioned_answers_alone():
    assert dpo(START, 50, [[0, 3]])[0][[1, 2, 4, 5]] == pytest.approx(START[[1, 2, 4, 5]])


def test_beta_and_agreement_decide_where_dpo_stops():
    scores, _ = dpo(START, 3000, [[0, 3]], agreement=0.8, beta=0.5)
    moved = (scores[0] - scores[3]) - (START[0] - START[3])
    assert moved == pytest.approx(np.log(0.8 / 0.2) / 0.5, abs=1e-6)
