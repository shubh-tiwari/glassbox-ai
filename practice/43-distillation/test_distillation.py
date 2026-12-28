"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
RNG = np.random.default_rng


@pytest.mark.parametrize("case", EXPECTED["soften"])
def test_soften(case):
    assert impl.soften(np.array(case["logits"]), case["temperature"]) == pytest.approx(case["chances"])


def test_soften_large_numbers_and_batches():
    out = impl.soften(np.array([[5000.0, 4999.0], [-5000.0, -5000.0]]))
    assert out == pytest.approx(np.array([[0.73105858, 0.26894142], [0.5, 0.5]]))


@pytest.mark.filterwarnings("error")
def test_kl():
    assert impl.kl(np.array([0.5, 0.5, 0.0]), np.array([0.25, 0.25, 0.5])) == pytest.approx(np.log(2))
    assert impl.kl(np.array([[0.2, 0.8], [1.0, 0.0]]), np.array([[0.2, 0.8], [0.5, 0.5]])) == pytest.approx([0, np.log(2)])
    assert impl.kl(np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.5, 0.0])) == pytest.approx(0)


@pytest.mark.parametrize("case", EXPECTED["loss"])
def test_loss_matches_the_page(case):
    loss, _ = impl.distill_loss(np.array([case["student"]]), np.array([case["teacher"]]), np.array([case["label"]]), case["temperature"], case["truth"])
    assert loss == pytest.approx(case["loss"])


@pytest.mark.parametrize(("temperature", "truth"), [(1.0, 0.0), (1.0, 1.0), (3.0, 0.3)])
def test_gradient_is_the_slope_of_the_loss(temperature, truth):
    student, teacher = RNG(1).normal(size=(2, 5, 3))
    labels = np.array([0, -1, 2, -1, 1])
    _, gradient = impl.distill_loss(student, teacher, labels, temperature, truth)
    assert gradient.shape == student.shape
    for i in np.ndindex(student.shape):
        step = np.zeros_like(student)
        step[i] = 1e-5
        up = impl.distill_loss(student + step, teacher, labels, temperature, truth)[0]
        down = impl.distill_loss(student - step, teacher, labels, temperature, truth)[0]
        assert gradient[i] == pytest.approx((up - down) / 2e-5, abs=1e-7)


def test_labels_count_among_the_labelled_only():
    student, teacher = RNG(2).normal(size=(2, 4, 3))
    some = impl.distill_loss(student, teacher, np.array([1, 2, -1, -1]), 1.0, 1.0)[0]
    alone = impl.distill_loss(student[:2], teacher[:2], np.array([1, 2]), 1.0, 1.0)[0]
    assert some == pytest.approx(alone)
    loss, gradient = impl.distill_loss(student, teacher, np.full(4, -1), 1.0, 1.0)
    assert loss == 0
    assert np.all(gradient == 0)


def test_the_square_keeps_the_balance():
    # For high temperatures the teacher's part tends to a fixed size, instead of fading away.
    student, teacher = RNG(3).normal(size=(2, 6, 4))
    sizes = [np.abs(impl.distill_loss(student, teacher, np.full(6, -1), t, 0.0)[1]).sum() for t in (20.0, 200.0)]
    assert sizes[1] == pytest.approx(sizes[0], rel=0.05)
    assert sizes[1] > 0.1


def test_inputs_stay_as_they_were():
    student, teacher = RNG(4).normal(size=(2, 3, 3))
    before = student.copy(), teacher.copy()
    impl.distill_loss(student, teacher, np.array([0, 1, -1]), 2.0, 0.5)
    assert np.array_equal(student, before[0])
    assert np.array_equal(teacher, before[1])


def world(n, seed):
    """Points, the teacher's logits, and noisy labels: every third one is wrong."""
    x = RNG(seed).normal(size=(n, 2))
    teacher = x @ np.array([[3.0, -3.0, 0.0], [1.0, 1.0, -4.0]])
    noise = RNG(seed + 1)
    labels = np.where(noise.random(n) < 1 / 3, noise.integers(0, 3, n), teacher.argmax(axis=1))
    return x, teacher, labels


def test_train_first_step():
    x, teacher, labels = world(8, 5)
    weights, bias = impl.train_student(x, teacher, labels, 2.0, 0.4, steps=1, rate=0.1)
    _, gradient = impl.distill_loss(np.zeros((8, 3)), teacher, labels, 2.0, 0.4)
    assert weights == pytest.approx(-0.1 * x.T @ gradient)
    assert bias == pytest.approx(-0.1 * gradient.sum(axis=0))


def test_unlabelled_examples_make_a_better_student():
    x, teacher, labels = world(300, 6)
    labels[12:] = -1
    new, truth, _ = world(2000, 9)

    def right(weights, bias):
        return np.mean((new @ weights + bias).argmax(axis=1) == truth.argmax(axis=1))

    taught = right(*impl.train_student(x, teacher, labels, 2.0, 0.1))
    alone = right(*impl.train_student(x, teacher, labels, 2.0, 1.0))
    assert taught > 0.97
    assert taught > alone + 0.03


def test_answer_loss_counts_only_the_answer():
    student, teacher = RNG(7).normal(size=(2, 2, 4, 5))
    mask = np.array([[0, 1, 1, 0], [0, 1, 0, 0]])
    by_hand = np.mean([impl.kl(impl.soften(teacher[a, t]), impl.soften(student[a, t])) for a, t in [(0, 1), (0, 2), (1, 1)]])
    assert impl.answer_loss(student, teacher, mask) == pytest.approx(by_hand)
    changed = student.copy()
    changed[:, 0] += RNG(8).normal(size=(2, 5))
    assert impl.answer_loss(changed, teacher, mask) == pytest.approx(by_hand)


def test_cover_or_pick():
    teacher = np.array([0.55, 0.0001, 0.4499])
    students = np.array([[0.98, 0.01, 0.01], [0.34, 0.33, 0.33], [0.01, 0.01, 0.98]])
    assert impl.best_match(teacher, students, "cover") == 1  # gives a third to an answer that the teacher never gives
    assert impl.best_match(teacher, students, "pick") == 0  # forgets the last answer
