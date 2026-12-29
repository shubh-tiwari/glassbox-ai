"""Run with pytest. Checks starter.py, or solution.py with PRACTICE_IMPL=solution."""

import importlib
import os

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
PICTURES, CAPTIONS = impl.draw_library()


def nearest(latent, numbers=40):
    """The caption of the picture in the library that looks most like this latent."""
    codec = impl.fit_codec(PICTURES, numbers)
    shown = impl.to_picture(codec, latent[None])[0]
    return CAPTIONS[int(((PICTURES - shown) ** 2).sum(axis=1).argmin())]


def test_latents_are_short_and_as_large_as_noise():
    codec = impl.fit_codec(PICTURES, 40)
    latents = impl.to_latent(codec, PICTURES)
    assert latents.shape == (72, 40)
    assert latents.std() == pytest.approx(1)


def test_there_and_back():
    codec = impl.fit_codec(PICTURES, 72)
    back = impl.to_picture(codec, impl.to_latent(codec, PICTURES))
    np.testing.assert_allclose(back, PICTURES, atol=1e-6)


def test_pixels_stay_between_black_and_white():
    codec = impl.fit_codec(PICTURES, 40)
    wild = impl.to_picture(codec, 10 * np.random.default_rng(0).normal(size=(5, 40)))
    assert wild.shape == (5, 256)
    assert wild.min() == 0 and wild.max() == 1


def test_read_prompt():
    vector = impl.read_prompt("a Large ring on the left")
    assert [w for w, v in zip(impl.WORDS, vector) if v] == ["large", "ring", "left"]
    assert np.sum(impl.read_prompt("")) == 0


def test_fitting():
    vectors = np.array([impl.read_prompt(c) for c in CAPTIONS])
    share = impl.fitting(impl.read_prompt("ring left"), vectors)
    assert share.sum() == pytest.approx(1)
    assert {c for c, s in zip(CAPTIONS, share) if s > 0} == {c for c in CAPTIONS if "ring" in c and "left" in c}
    np.testing.assert_allclose(share[share > 0], 1 / 6)
    np.testing.assert_allclose(impl.fitting(impl.read_prompt(""), vectors), 1 / 72)


def test_add_noise():
    clean, noise = np.array([1.0, 3.0]), np.array([5.0, -1.0])
    np.testing.assert_allclose(impl.add_noise(clean, noise, 0.25), [2, 2])
    np.testing.assert_allclose(impl.add_noise(clean, noise, 1), noise)


def test_predict_clean_by_hand():
    latents = np.array([[1.0], [-1.0]])
    # At t = 0.5 and x = 0.5: the distances are 0 and 1, so the chances are 1 and e^-2, before scaling.
    want = (1 - np.exp(-2)) / (1 + np.exp(-2))
    np.testing.assert_allclose(impl.predict_clean(np.array([0.5]), 0.5, latents, np.array([0.5, 0.5])), [want])


def test_pure_noise_says_nothing():
    latents = np.random.default_rng(1).normal(size=(10, 4))
    share = np.full(10, 0.1)
    np.testing.assert_allclose(impl.predict_clean(np.ones(4), 1.0, latents, share), latents.mean(axis=0))


@pytest.mark.filterwarnings("error")
def test_predict_clean_with_hardly_any_noise():
    latents = 100 * np.eye(3)
    share = np.array([0.0, 0.5, 0.5])
    np.testing.assert_allclose(impl.predict_clean(latents[2], 0.001, latents, share), latents[2])
    np.testing.assert_allclose(impl.predict_clean(latents[0] + 0.1 * latents[1], 0.001, latents, share), latents[1])


def test_guided():
    plain, prompted = np.array([1.0, 0.0]), np.array([2.0, 0.0])
    for scale, first in [(0, 1), (1, 2), (3, 4)]:
        np.testing.assert_allclose(impl.guided(plain, prompted, scale), [first, 0])


def test_generate_returns_every_step():
    path = impl.generate("ring", seed=3, steps=7)
    assert len(path) == 8
    np.testing.assert_allclose(path[0], np.random.default_rng(3).normal(size=40))


def test_one_step_gives_the_blurred_mean():
    codec = impl.fit_codec(PICTURES, 40)
    np.testing.assert_allclose(impl.generate("", seed=0, steps=1)[-1], impl.to_latent(codec, PICTURES).mean(axis=0), atol=1e-9)


@pytest.mark.parametrize("prompt", ["large ring top left", "small cross bottom right", "large square middle center"])
def test_it_draws_what_you_ask_for(prompt):
    assert nearest(impl.generate(prompt, seed=1)[-1]) == prompt


@pytest.mark.parametrize("seed", range(6))
def test_a_short_prompt_leaves_the_rest_to_the_seed(seed):
    assert "ring" in nearest(impl.generate("ring", seed)[-1])


def test_the_seed_decides():
    first = impl.generate("ring", seed=1)
    np.testing.assert_array_equal(first[-1], impl.generate("ring", seed=1)[-1])
    assert len({nearest(impl.generate("ring", seed)[-1]) for seed in range(8)}) > 3
