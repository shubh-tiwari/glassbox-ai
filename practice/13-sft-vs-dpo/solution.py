"""Two ways to tune a model on one prompt: copy examples (SFT) or learn from comparisons (DPO). Reference answer.

The model can give one of a few fixed answers. It is a list of scores, one per answer;
softmax turns the scores into probabilities. Training changes the scores.
"""

import numpy as np


def softmax(scores):
    """Scores to probabilities. Written for you."""
    e = np.exp(scores - np.max(scores))
    return e / e.sum()


def sft_step(scores, examples, learning_rate):
    """One gradient step of supervised fine-tuning. Returns (new_scores, loss).

    examples[i] is the share of the demonstrations that are answer i.
    Loss: the average of -log(probability of the demonstrated answer).
    Its gradient for the scores is probabilities - examples.
    """
    p = softmax(scores)
    loss = -float(np.sum(examples * np.log(p)))
    return scores - learning_rate * (p - examples), loss


def dpo_margin(scores, reference, winner, loser, beta):
    """How much further apart the pair is than in the reference model, times beta.

    beta * [(log p(winner) - log p(loser)) - (the same for the reference)].
    Because log p is a score minus a constant, score differences are all you need.
    """
    return beta * ((scores[winner] - scores[loser]) - (reference[winner] - reference[loser]))


def dpo_step(scores, reference, pairs, agreement, beta, learning_rate):
    """One gradient step of direct preference optimization. Returns (new_scores, loss).

    pairs is a list of (winner, loser). agreement is the share of labellers who picked the winner;
    the rest picked the loser. With s = sigmoid(margin), one pair has
      loss     = -agreement * log(s) - (1 - agreement) * log(1 - s)
      gradient = beta * (s - agreement) for the winner's score, and minus that for the loser's
    Average both over the pairs.
    """
    gradient = np.zeros_like(scores)
    loss = 0.0
    for winner, loser in pairs:
        margin = dpo_margin(scores, reference, winner, loser, beta)
        s = 1 / (1 + np.exp(-margin))
        loss += agreement * np.logaddexp(0, -margin) + (1 - agreement) * np.logaddexp(0, margin)
        gradient[winner] += beta * (s - agreement)
        gradient[loser] -= beta * (s - agreement)
    return scores - learning_rate * gradient / len(pairs), float(loss / len(pairs))


def kl(p, q):
    """KL divergence of p from q, in nats: how far the tuned model p has moved from the starting model q."""
    return float(np.sum(p * np.log(p / q)))
