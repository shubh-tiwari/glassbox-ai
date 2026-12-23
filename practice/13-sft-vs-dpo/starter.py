"""Two ways to tune a model on one prompt: copy examples (SFT) or learn from comparisons (DPO). Fill in every TODO, then run pytest.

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
    # TODO 1. p = softmax(scores). The loss is minus the sum of examples · log(p).
    # TODO 2. Step against the gradient, p - examples. Return the new scores and the loss as a float.
    raise NotImplementedError("sft_step")


def dpo_margin(scores, reference, winner, loser, beta):
    """How much further apart the pair is than in the reference model, times beta.

    beta * [(log p(winner) - log p(loser)) - (the same for the reference)].
    Because log p is a score minus a constant, score differences are all you need.
    """
    # TODO 3. (winner's score - loser's score) now, minus the same in the reference, times beta.
    raise NotImplementedError("dpo_margin")


def dpo_step(scores, reference, pairs, agreement, beta, learning_rate):
    """One gradient step of direct preference optimization. Returns (new_scores, loss).

    pairs is a list of (winner, loser). agreement is the share of labellers who picked the winner;
    the rest picked the loser. With s = sigmoid(margin), one pair has
      loss     = -agreement * log(s) - (1 - agreement) * log(1 - s)
      gradient = beta * (s - agreement) for the winner's score, and minus that for the loser's
    Average both over the pairs.
    """
    # TODO 4. For each pair, compute the margin and s = sigmoid(margin). Add up the loss.
    #         np.logaddexp(0, -margin) is a safe way to write -log(s).
    # TODO 5. Add beta · (s - agreement) to the winner's gradient and subtract it from the loser's.
    # TODO 6. Divide by the number of pairs, take the step, and return (new_scores, loss).
    raise NotImplementedError("dpo_step")


def kl(p, q):
    """KL divergence of p from q, in nats: how far the tuned model p has moved from the starting model q."""
    # TODO 7. Sum of p · log(p / q).
    raise NotImplementedError("kl")
