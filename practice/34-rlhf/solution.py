"""A reward model from choices, a policy gradient with a leash, PPO's loss and best of n, in NumPy."""

import numpy as np


def choice_chance(chosen, other):
    """The chance that people choose the first answer, from the rewards of both (arrays or numbers)."""
    return np.exp(-np.logaddexp(0, np.subtract(other, chosen)))  # 1 / (1 + e^-(chosen - other)), without overflow


def reward_loss(weights, chosen, other, decay=0.0):
    """Loss of a reward model with one price per feature, and its gradient. Returns (loss, gradient)."""
    gaps = chosen - other
    margin = gaps @ weights
    loss = np.mean(np.logaddexp(0, -margin)) + decay / 2 * np.sum(weights**2)
    gradient = -((1 - choice_chance(margin, 0)) @ gaps) / len(gaps) + decay * weights
    return loss, gradient


def fit_reward(chosen, other, steps=2000, rate=0.3, decay=0.0):
    """Train the prices with plain gradient descent, starting at zero."""
    weights = np.zeros(chosen.shape[1])
    for _ in range(steps):
        weights = weights - rate * reward_loss(weights, chosen, other, decay)[1]
    return weights


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def policy_gradient(logits, start, answers, rewards, beta):
    """The direction in which to move the logits so that the reward, less the price of moving, goes up."""
    p = softmax(logits)
    score = rewards - beta * np.log(p[answers] / start[answers])
    advantage = score - score.mean()
    gradient = np.zeros_like(p)
    np.add.at(gradient, answers, advantage)
    return (gradient - advantage.sum() * p) / len(answers)


def leashed_policy(start, reward, beta):
    """The best policy for a reward and a leash beta: start * e^(reward / beta), scaled to add up to 1."""
    return softmax(np.log(start) + reward / beta)


def ppo_loss(new_logp, old_logp, advantage, clip=0.2):
    """PPO's clipped loss over a batch of answers. Lower is better."""
    ratio = np.exp(new_logp - old_logp)
    return -np.mean(np.minimum(ratio * advantage, np.clip(ratio, 1 - clip, 1 + clip) * advantage))


def best_of_n(p, reward, n):
    """The chance of every answer if you draw n from p and keep the one with the highest reward (all rewards differ)."""
    order = np.argsort(reward)
    upto = np.cumsum(p[order])
    upto = np.minimum(upto / upto[-1], 1)
    result = np.empty_like(upto)
    result[order] = np.diff(upto**n, prepend=0)
    return result
