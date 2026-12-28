"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())

# The 50 answers from the page: 0 to 4 right steps, 0 to 9 extra sentences.
ANSWERS = np.array([[right, extra] for right in range(5) for extra in range(10)], dtype=float)
TRUTH = ANSWERS[:, 0] - 0.1 * (ANSWERS[:, 1] - 2) ** 2
START = np.exp(-((ANSWERS - 1.5) ** 2).sum(axis=1) / 2)
START /= START.sum()


def test_choice_chance():
    np.testing.assert_allclose(impl.choice_chance(np.array([1.0, 0.0, 3.0]), np.array([0.0, 0.0, 5.0])), [0.731059, 0.5, 0.119203], atol=1e-6)


def test_the_loss_of_a_model_that_knows_nothing():
    loss, gradient = impl.reward_loss(np.zeros(2), np.array([[1.0, 0.0]]), np.array([[0.0, 2.0]]))
    assert loss == pytest.approx(np.log(2))
    np.testing.assert_allclose(gradient, [-0.5, 1.0])


@pytest.mark.parametrize("decay", [0.0, 0.3])
def test_the_gradient_is_the_slope_of_the_loss(decay):
    rng = np.random.default_rng(1)
    chosen, other, w = rng.normal(size=(20, 3)), rng.normal(size=(20, 3)), rng.normal(size=3)
    slope = [(impl.reward_loss(w + e, chosen, other, decay)[0] - impl.reward_loss(w - e, chosen, other, decay)[0]) / 2e-5 for e in np.eye(3) * 1e-5]
    np.testing.assert_allclose(impl.reward_loss(w, chosen, other, decay)[1], slope, atol=1e-6)


def test_the_loss_does_not_overflow():
    loss, gradient = impl.reward_loss(np.array([1.0]), np.array([[0.0]]), np.array([[1000.0]]))
    assert loss == pytest.approx(1000) and np.isfinite(gradient).all()


@pytest.mark.parametrize("case", EXPECTED["fits"], ids=lambda c: c["name"])
def test_fit_reward_finds_the_same_prices_as_the_page(case):
    pairs = np.array(case["choices"])
    w = impl.fit_reward(ANSWERS[pairs[:, 0]], ANSWERS[pairs[:, 1]], decay=0.02)
    np.testing.assert_allclose(w, case["weights"], atol=1e-4)


def test_fit_reward_finds_the_prices_behind_the_choices():
    rng, prices = np.random.default_rng(2), np.array([1.0, -0.5])
    a, b = rng.uniform(0, 3, (4000, 2)), rng.uniform(0, 3, (4000, 2))
    first = rng.random(4000) < 1 / (1 + np.exp((b - a) @ prices))
    w = impl.fit_reward(np.where(first[:, None], a, b), np.where(first[:, None], b, a), steps=500)
    np.testing.assert_allclose(w, prices, atol=0.12)


def test_policy_gradient_by_hand():
    # Two answers, equally likely. The first was written twice and is good, the second twice and is bad.
    g = impl.policy_gradient(np.zeros(2), np.array([0.5, 0.5]), np.array([0, 1, 1, 0]), np.array([1.0, 0.0, 0.0, 1.0]), beta=0.0)
    np.testing.assert_allclose(g, [0.25, -0.25])


def test_equal_rewards_push_nowhere():
    g = impl.policy_gradient(np.array([1.0, 0.0, -1.0]), np.array([0.6652410, 0.2447285, 0.0900306]), np.array([0, 0, 1]), np.full(3, 7.0), beta=0.5)
    np.testing.assert_allclose(g, 0, atol=1e-6)


def test_the_leash_pulls_back():
    # No reward at all, but the first answer has become too likely.
    g = impl.policy_gradient(np.array([2.0, 0.0]), np.array([0.5, 0.5]), np.array([0, 1]), np.zeros(2), beta=1.0)
    assert g[0] < 0 < g[1]


@pytest.mark.parametrize("case", EXPECTED["leashed"], ids=lambda c: f"beta {c['beta']}")
def test_leashed_policy(case):
    p = impl.leashed_policy(START, ANSWERS @ np.array(case["weights"]), case["beta"])
    np.testing.assert_allclose(p, case["odds"], atol=1e-8)


def test_leashed_policy_with_a_tiny_beta():
    np.testing.assert_allclose(impl.leashed_policy(np.array([0.5, 0.5]), np.array([1.0, 0.0]), 1e-4), [1, 0], atol=1e-12)


def test_training_ends_at_the_leashed_policy():
    rng = np.random.default_rng(3)
    start, reward, logits = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 2.0]), np.log([0.5, 0.3, 0.2])
    for _ in range(1500):
        p = np.exp(logits) / np.exp(logits).sum()
        answers = rng.choice(3, size=64, p=p)
        logits = logits + 0.2 * impl.policy_gradient(logits, start, answers, reward[answers], beta=1.0)
    np.testing.assert_allclose(np.exp(logits) / np.exp(logits).sum(), impl.leashed_policy(start, reward, 1.0), atol=0.02)


@pytest.mark.parametrize(
    "ratio, advantage, loss",
    [(1.0, 2.0, -2.0), (1.1, 1.0, -1.1), (1.5, 1.0, -1.2), (0.5, 1.0, -0.5), (0.5, -1.0, 0.8), (1.5, -1.0, 1.5)],
)
def test_ppo_loss(ratio, advantage, loss):
    # A gain stops at the clip. A loss is always counted in full.
    assert impl.ppo_loss(np.log([ratio]), np.zeros(1), np.array([advantage])) == pytest.approx(loss)


def test_ppo_loss_clips_every_answer_by_itself():
    assert impl.ppo_loss(np.log([2.0, 0.5]), np.zeros(2), np.ones(2)) == pytest.approx(-(1.2 + 0.5) / 2)


@pytest.mark.parametrize("case", EXPECTED["bestOf"], ids=lambda c: f"best of {c['n']}")
def test_best_of_n(case):
    p = impl.best_of_n(START, ANSWERS @ np.array(case["weights"]), case["n"])
    np.testing.assert_allclose(p, case["odds"], atol=1e-8)


def test_a_wrong_reward_does_harm_if_you_follow_it_too_far():
    reward = ANSWERS @ np.array([1.0, 0.45])  # people liked long answers a bit too much
    quality = [impl.leashed_policy(START, reward, beta) @ TRUTH for beta in (1.0, 0.25, 0.05)]
    assert quality[1] > quality[0] > START @ TRUTH > quality[2]
