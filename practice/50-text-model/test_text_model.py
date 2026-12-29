"""Run with pytest. Checks starter.py, or solution.py with PRACTICE_IMPL=solution."""

import importlib
import os

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
MODEL = impl.build_model()
D = MODEL["embed"].shape[1]


def next_word(text):
    return impl.VOCAB[int(impl.forward(MODEL, impl.encode(text))[0][-1].argmax())]


def test_encode_starts_with_the_start_token():
    assert list(impl.encode("the cat")) == [0, 2, 4]
    assert list(impl.encode("")) == [0]


def test_encode_unknown_words():
    assert list(impl.encode("the zebra .")) == [0, 2, 1, 12]


def test_embed_adds_the_place():
    x = impl.embed(MODEL, [0, 2, 2])
    assert x.shape == (3, D)
    np.testing.assert_allclose(x[1], MODEL["embed"][2] + MODEL["places"][1])
    assert not np.allclose(x[1], x[2]), "the same word at two places is not the same vector"


def test_rms_norm():
    x = np.array([[3.0, 4.0], [30.0, 40.0]])
    out = impl.rms_norm(x)
    np.testing.assert_allclose((out**2).mean(axis=1), [1, 1])
    np.testing.assert_allclose(out[0], out[1])


def random_head(d=6, width=4):
    rng = np.random.default_rng(1)
    return {name: rng.normal(size=(d, width)) for name in "qkv"} | {"o": rng.normal(size=(width, d))}


def test_attention_weights_add_up_and_never_look_ahead():
    x = np.random.default_rng(0).normal(size=(5, 6))
    weights, out = impl.attention(x, random_head())
    assert weights.shape == (5, 5) and out.shape == (5, 6)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert np.all(weights[np.triu_indices(5, 1)] == 0)


def test_attention_by_hand():
    w = {"q": np.eye(2), "k": np.eye(2), "v": np.eye(2), "o": 2 * np.eye(2)}
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    _, out = impl.attention(x, w)
    share = np.exp(1 / np.sqrt(2)) / (1 + np.exp(1 / np.sqrt(2)))
    np.testing.assert_allclose(out, [[2, 0], [2 * (1 - share), 2 * share]])


def test_mlp_by_hand():
    w = {"up": np.array([[1.0, -1.0]]), "bias": np.array([-1.0, 0.0]), "down": np.array([[10.0], [100.0]])}
    np.testing.assert_allclose(impl.mlp(np.array([[3.0], [-2.0], [0.5]]), w), [[20], [200], [0]])


def test_block_adds_to_the_path():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 6))
    silent = {"attention": {**random_head(), "o": np.zeros((4, 6))}, "mlp": {"up": np.ones((6, 3)), "bias": np.zeros(3), "down": np.zeros((3, 6))}}
    np.testing.assert_allclose(impl.block(x, silent), x)


def test_block_runs_the_mlp_on_the_result_of_the_attention():
    x = np.random.default_rng(3).normal(size=(4, 6))
    w = {"attention": random_head(), "mlp": {"up": np.ones((6, 3)), "bias": np.zeros(3), "down": np.ones((3, 6))}}
    middle = x + impl.attention(impl.rms_norm(x), w["attention"])[1]
    np.testing.assert_allclose(impl.block(x, w), middle + impl.mlp(impl.rms_norm(middle), w["mlp"]))


def test_forward_shapes():
    scores, states = impl.forward(MODEL, impl.encode("the cat sat"))
    assert scores.shape == (4, len(impl.VOCAB))
    assert [s.shape for s in states] == [(4, D)] * 3
    np.testing.assert_allclose(scores, impl.read_out(MODEL, states[-1]))


def test_later_words_change_nothing_before_them():
    a, _ = impl.forward(MODEL, impl.encode("the red dog ran"))
    b, _ = impl.forward(MODEL, impl.encode("the red dog sat"))
    np.testing.assert_allclose(a[:4], b[:4])


@pytest.mark.parametrize(("text", "word"), [("the", "cat"), ("the cat", "sat"), ("the dog", "ran"), ("the red", "mat")])
def test_it_knows_what_usually_follows(text, word):
    assert next_word(text) == word


@pytest.mark.parametrize(("text", "word"), [("the cat sat on the", "mat"), ("the dog ran to the", "house")])
def test_it_knows_phrases(text, word):
    assert next_word(text) == word


@pytest.mark.parametrize(("text", "word"), [("the red dog ran to the red", "dog"), ("cat ran on the mat . the cat", "ran"), ("dog dog mat cat house dog mat", "cat")])
def test_it_repeats_what_it_read_before(text, word):
    assert next_word(text) == word


def test_generate():
    assert impl.generate(MODEL, "the cat", 0) == "the cat"
    assert impl.generate(MODEL, "the cat", 5) == "the cat sat on the mat ."
    assert impl.generate(MODEL, "dog", 4) == "dog ran to the house"
