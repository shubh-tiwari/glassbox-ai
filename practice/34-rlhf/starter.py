"""A reward model from choices, a policy gradient with a leash, PPO's loss and best of n, in NumPy.

Fill in every TODO, then run pytest.
Never change an array you were given: return new ones.
"""

import numpy as np


def choice_chance(chosen, other):
    """The chance that people choose the first answer, from the rewards of both (arrays or numbers).

    Bradley-Terry: 1 / (1 + e^-(chosen - other)). Equal rewards give one half.
    """
    # TODO 1.
    raise NotImplementedError("choice_chance")


def reward_loss(weights, chosen, other, decay=0.0):
    """Loss of a reward model with one price per feature, and its gradient. Returns (loss, gradient).

    chosen and other have one row per comparison and one column per feature. The reward of an answer is
    features @ weights. The loss is the mean of -ln(chance of the choice), plus decay / 2 * sum(weights^2).
    """
    # TODO 2. Only the difference between the two rows counts.
    # TODO 3. The gradient of -ln(chance) is -(1 - chance) * difference. A choice that was expected teaches little.
    # It must not overflow when a reward gap is 1,000 (np.logaddexp helps).
    raise NotImplementedError("reward_loss")


def fit_reward(chosen, other, steps=2000, rate=0.3, decay=0.0):
    """Train the prices with plain gradient descent, starting at zero. Returns the weights."""
    # TODO 4.
    raise NotImplementedError("fit_reward")


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def policy_gradient(logits, start, answers, rewards, beta):
    """The direction in which to move the logits so that the reward, less the price of moving, goes up.

    logits: one per possible answer. start: the chances before training. answers: the numbers of the answers the
    model wrote, drawn from softmax(logits). rewards: one per written answer.
    """
    # TODO 5. Score every written answer: reward - beta * ln(chance now / chance at the start).
    # TODO 6. Subtract the mean score of the batch: better than average pushes up, worse pushes down.
    # TODO 7. For one answer a, the gradient of ln(chance of a) is (1 at a, 0 elsewhere) - softmax(logits).
    #         Return the mean over the batch of advantage * that. An answer can occur more than once.
    raise NotImplementedError("policy_gradient")


def leashed_policy(start, reward, beta):
    """The best policy for a reward and a leash beta: start * e^(reward / beta), scaled to add up to 1."""
    # TODO 8. It must also work with a tiny beta, where e^(reward / beta) alone is too large for a float.
    raise NotImplementedError("leashed_policy")


def ppo_loss(new_logp, old_logp, advantage, clip=0.2):
    """PPO's clipped loss over a batch of answers. Lower is better.

    The ratio says how much more likely an answer is now than when it was written: e^(new - old).
    """
    # TODO 9. Take the smaller of ratio * advantage and clipped ratio * advantage, per answer.
    # TODO 10. Return minus the mean, because losses go down.
    raise NotImplementedError("ppo_loss")


def best_of_n(p, reward, n):
    """The chance of every answer if you draw n from p and keep the one with the highest reward (all rewards differ).

    An answer wins if all n are at most as good as it, but not all are worse.
    """
    # TODO 11. Sort by reward and add up the chances. "All n at most this good" has the chance (sum so far)^n.
    # TODO 12. Put the results back in the order of p.
    raise NotImplementedError("best_of_n")
