"""GRPO: check answers with a program, compare each with its group, and learn from the difference.

Fill in every TODO, then run pytest.
A batch holds several questions and a group of answers for each, so arrays start with (questions, group).
"""

import re  # noqa: F401 (you will need it)

import numpy as np


def read_answer(text):
    """The number the model answers, as an int, or None if it does not give exactly one.

    Only the last line counts. It must be "Answer: " and one whole number, perhaps negative, and nothing after it.
    Spaces around it are fine. "Answer: 12, 22" is not one number, and must not pass.
    """
    # TODO 1. re.fullmatch looks at all of a line. Do not use \d: it also matches digits of other scripts.
    raise NotImplementedError("read_answer")


def reward(text, truth, tokens, price=0.0):
    """1 point for the right answer, less `price` for every 100 tokens. A wrong answer gets 0 and pays nothing."""
    # TODO 2.
    raise NotImplementedError("reward")


def advantages(rewards):
    """Compare every answer with its own group: minus the mean, divided by the standard deviation (of the group itself).

    rewards has the shape (questions, group). A group in which all rewards are equal gets zeros.
    """
    # TODO 3. Rounding can leave a tiny spread where there is none: treat everything below 1e-9 as equal.
    raise NotImplementedError("advantages")


def can_teach(chance, group):
    """The chance that a group has both right and wrong answers, if each is right with `chance`."""
    # TODO 4. All but two cases.
    raise NotImplementedError("can_teach")


def update(logits, did, could, advantage, rate):
    """One plain policy gradient step for a policy with a few habits. Returns the new logits.

    logits: one per habit. The habit is used with a chance of 1 / (1 + e^-logit) whenever there is an occasion.
    did, could: (questions, group, habits), how often an answer used each habit, and how often it could have.
    The gradient of an answer's log-probability is did - could * chance. Weight it with the advantage of the answer
    and take the mean over all answers.
    """
    # TODO 5.
    raise NotImplementedError("update")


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
    # TODO 6. Every answer weighs the same, however long it is.
    raise NotImplementedError("grpo_loss")
