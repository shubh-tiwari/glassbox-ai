"""GRPO: check answers with a program, compare each with its group, and learn from the difference.

Reference answer.
A batch holds several questions and a group of answers for each, so arrays start with (questions, group).
"""

import re

import numpy as np


def read_answer(text):
    """The number the model answers, as an int, or None if it does not give exactly one.

    Only the last line counts. It must be "Answer: " and one whole number, perhaps negative, and nothing after it.
    Spaces around it are fine. "Answer: 12, 22" is not one number, and must not pass.
    """
    lines = text.strip().splitlines()
    match = re.fullmatch(r"\s*Answer:\s*(-?[0-9]+)\s*", lines[-1]) if lines else None
    return int(match[1]) if match else None


def reward(text, truth, tokens, price=0.0):
    """1 point for the right answer, less `price` for every 100 tokens. A wrong answer gets 0 and pays nothing."""
    return 1 - price * tokens / 100 if read_answer(text) == truth else 0.0


def advantages(rewards):
    """Compare every answer with its own group: minus the mean, divided by the standard deviation (of the group itself).

    rewards has the shape (questions, group). A group in which all rewards are equal gets zeros.
    """
    gap = rewards - rewards.mean(axis=1, keepdims=True)
    spread = rewards.std(axis=1, keepdims=True)
    equal = spread < 1e-9
    return np.where(equal, 0, gap / np.where(equal, 1, spread))


def can_teach(chance, group):
    """The chance that a group has both right and wrong answers, if each is right with `chance`."""
    return 1 - chance**group - (1 - chance) ** group


def update(logits, did, could, advantage, rate):
    """One plain policy gradient step for a policy with a few habits. Returns the new logits.

    logits: one per habit. The habit is used with a chance of 1 / (1 + e^-logit) whenever there is an occasion.
    did, could: (questions, group, habits), how often an answer used each habit, and how often it could have.
    The gradient of an answer's log-probability is did - could * chance. Weight it with the advantage of the answer
    and take the mean over all answers.
    """
    chance = 1 / (1 + np.exp(-logits))
    gradient = (did - could * chance) * advantage[..., None]
    return logits + rate * gradient.mean(axis=(0, 1))


def grpo_loss(new_logp, old_logp, start_logp, mask, advantage, clip=0.2, beta=0.04):
    """The loss of the real method, for a language model. Lower is better.

    The three logp arrays have the shape (answers, tokens): the log-probability of every token that was written, now,
    when it was written, and in the model from before the training. mask is 1 for tokens that belong to the answer and
    0 for padding. advantage has one number per answer.
    Every token has two parts:
    - gain: min(ratio * advantage, clipped ratio * advantage), where ratio = e^(new - old), as in PPO
    - drift: e^(start - new) - (start - new) - 1, an estimate of the KL divergence that is never negative
    Take gain - beta * drift, the mean over the tokens of each answer, then the mean over the answers.
    """
    ratio = np.exp(new_logp - old_logp)
    a = advantage[:, None]
    gain = np.minimum(ratio * a, np.clip(ratio, 1 - clip, 1 + clip) * a)
    away = start_logp - new_logp
    drift = np.exp(away) - away - 1
    per_answer = ((gain - beta * drift) * mask).sum(axis=1) / mask.sum(axis=1)
    return -per_answer.mean()
