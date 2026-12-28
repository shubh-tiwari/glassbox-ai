"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("7 + 8 = 15, carry 1.\nAnswer: 85", 85),
        ("  Answer:   -3  \n", -3),
        ("Answer: 85, 95, 105", None),
        ("Answer: 85 or so", None),
        ("Answer: 85.5", None),
        ("The answer is 85", None),
        ("Answer: 85\nNo, wait.", None),
        ("Answer: 85\nAnswer: 95", 95),
        ("Answer: \u0668\u0665", None),
        ("", None),
    ],
)
def test_read_answer(text, answer):
    assert impl.read_answer(text) == answer


def test_reward():
    assert impl.reward("Answer: 85", 85, 40) == 1
    assert impl.reward("Answer: 85", 85, 40, price=0.2) == pytest.approx(0.92)
    assert impl.reward("Answer: 75", 85, 40, price=0.2) == 0
    assert impl.reward("Answer: 75, 85", 85, 40) == 0


def test_advantages():
    np.testing.assert_allclose(impl.advantages(np.array(EXPECTED["rewards"], dtype=float)), EXPECTED["advantages"], atol=1e-9)


def test_equal_rewards_teach_nothing_despite_rounding():
    np.testing.assert_array_equal(impl.advantages(np.full((2, 3), 0.1)), np.zeros((2, 3)))


def test_can_teach():
    assert impl.can_teach(0.5, 2) == pytest.approx(0.5)
    assert impl.can_teach(0.01, 8) == pytest.approx(0.0773, abs=1e-4)
    assert impl.can_teach(0.0, 8) == impl.can_teach(1.0, 8) == 0


def test_update_follows_the_gradient():
    habits = np.array(EXPECTED["habits"])
    logits = np.log(habits / (1 - habits))
    did, could = [], []
    for a in EXPECTED["answers"]:
        easy = [s["written"] for s in a["steps"] if not s["carry"]]
        hard = [s["written"] for s in a["steps"] if s["carry"]]
        did.append([sum(easy), sum(hard), a["guesses"]])
        could.append([len(easy), len(hard), 1])
    did, could = np.array([did], dtype=float), np.array([could], dtype=float)
    weights = np.array([[1.4, -0.7, -0.7]])
    wanted = logits + 0.5 * weights @ np.array([a["gradient"] for a in EXPECTED["answers"]]) / 3
    np.testing.assert_allclose(impl.update(logits, did, could, weights, 0.5), wanted[0])


def write(random, logits, questions=8, group=8, carries=2, easy=2):
    """Answers of the policy from the page, without the guesses. Returns did, could, right and tokens."""
    chance = 1 / (1 + np.exp(-logits))
    could = np.broadcast_to(np.array([easy, carries], dtype=float), (questions, group, 2))
    did = random.binomial(could.astype(int), chance).astype(float)
    in_head = could - did
    right = random.random((questions, group)) < 0.97 ** in_head[..., 0] * 0.35 ** in_head[..., 1] * 0.99 ** did.sum(axis=2)
    return did, could, right, 2 + 16 * did.sum(axis=2) + 2 * in_head.sum(axis=2)


def train(everybody_pays, carries, steps=150):
    random = np.random.default_rng(3)
    logits = np.array([-2.2, -2.2])
    for _ in range(steps):
        did, could, right, tokens = write(random, logits, carries=carries)
        rewards = right - 0.2 * tokens / 100 * (True if everybody_pays else right)
        logits = impl.update(logits, did, could, impl.advantages(rewards), 0.3)
    return 1 / (1 + np.exp(-logits))


def test_it_learns_to_write_out_carries_only():
    easy, hard = train(everybody_pays=False, carries=2)
    assert hard > 0.9
    assert easy < 0.1


def test_if_wrong_answers_pay_it_learns_to_give_up():
    _, hard = train(everybody_pays=True, carries=7)
    assert hard < 0.05


OLD = np.log(np.array([[0.5, 0.25, 0.5], [0.4, 0.5, 0.9]]))
MASK = np.array([[1, 1, 1], [1, 1, 0]])


def test_loss_before_any_change():
    assert impl.grpo_loss(OLD, OLD, OLD, MASK, np.array([1.0, -0.4])) == pytest.approx(-0.3)


def test_loss_is_clipped():
    new = OLD + np.log(2)
    # A better answer cannot gain more than 1.2 times its advantage; a worse one pays in full.
    assert impl.grpo_loss(new, OLD, new, MASK, np.array([1.0, 0.0])) == pytest.approx(-0.6)
    assert impl.grpo_loss(new, OLD, new, MASK, np.array([0.0, -1.0])) == pytest.approx(1.0)


def test_drift_costs_something_in_both_directions():
    none = np.zeros(2)
    up = impl.grpo_loss(OLD + 0.5, OLD, OLD, MASK, none, beta=1.0)
    down = impl.grpo_loss(OLD - 0.5, OLD, OLD, MASK, none, beta=1.0)
    assert up == pytest.approx(np.exp(-0.5) + 0.5 - 1)
    assert down == pytest.approx(np.exp(0.5) - 0.5 - 1)


def test_padding_does_not_count():
    new = OLD.copy()
    new[1, 2] = -50.0
    a = np.array([0.5, 0.5])
    assert impl.grpo_loss(new, OLD, OLD, MASK, a) == pytest.approx(impl.grpo_loss(OLD, OLD, OLD, MASK, a))
