"""Train the smallest language model there is: a table of next-token scores. Fill in every TODO, then run pytest."""

import numpy as np


def build_vocab(text):
    """The distinct tokens of a space-separated text, in order of first appearance."""
    return list(dict.fromkeys(text.split()))


def pair_counts(text, vocab):
    """counts[a, b] = how many times token b comes right after token a."""
    # TODO 1. For every token and the one right after it, add 1 to counts[current, next].
    raise NotImplementedError("pair_counts")


def softmax(logits):
    """Turn each row of scores into probabilities."""
    # TODO 2. Subtract each row's maximum, exponentiate, divide by the row's sum.
    raise NotImplementedError("softmax")


def loss(logits, counts):
    """Mean cross-entropy over all pairs, in nats: the average of -ln p(next token | current token)."""
    # TODO 3. Average -ln p(next | current) over all pairs: weight each -ln p by its count, then divide by the number of pairs.
    raise NotImplementedError("loss")


def gradient(logits, counts):
    """Gradient of the loss. Row a is (times a was seen × predicted probabilities − actual counts) ÷ pairs."""
    # TODO 4. For row a: (times a was seen × softmax(row a) − counts of row a) ÷ number of pairs.
    raise NotImplementedError("gradient")


def train(counts, learning_rate, steps):
    """Gradient descent from all-zero logits. Returns (logits, losses); losses[t] is the loss after t steps."""
    # TODO 5. Start from zeros and record the loss.
    # TODO 6. Each step: subtract learning_rate × gradient, then record the loss again.
    raise NotImplementedError("train")


def loss_floor(counts):
    """The lowest training loss this kind of model can reach: predict exactly the observed frequencies."""
    # TODO 7. The best prediction is the observed frequency: counts ÷ row total.
    #         Return the mean cross-entropy of those frequencies, skipping pairs that never occur.
    raise NotImplementedError("loss_floor")
