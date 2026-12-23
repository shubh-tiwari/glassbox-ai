"""Train the smallest language model there is: a table of next-token scores. Reference answer."""

import numpy as np


def build_vocab(text):
    """The distinct tokens of a space-separated text, in order of first appearance."""
    return list(dict.fromkeys(text.split()))


def pair_counts(text, vocab):
    """counts[a, b] = how many times token b comes right after token a."""
    index = {token: i for i, token in enumerate(vocab)}
    counts = np.zeros((len(vocab), len(vocab)))
    ids = [index[token] for token in text.split()]
    for a, b in zip(ids, ids[1:]):
        counts[a, b] += 1
    return counts


def softmax(logits):
    """Turn each row of scores into probabilities."""
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def loss(logits, counts):
    """Mean cross-entropy over all pairs, in nats: the average of -ln p(next token | current token)."""
    log_probs = logits - logits.max(axis=-1, keepdims=True)
    log_probs = log_probs - np.log(np.exp(log_probs).sum(axis=-1, keepdims=True))
    return float(-(counts * log_probs).sum() / counts.sum())


def gradient(logits, counts):
    """Gradient of the loss. Row a is (times a was seen × predicted probabilities − actual counts) ÷ pairs."""
    seen = counts.sum(axis=1, keepdims=True)
    return (seen * softmax(logits) - counts) / counts.sum()


def train(counts, learning_rate, steps):
    """Gradient descent from all-zero logits. Returns (logits, losses); losses[t] is the loss after t steps."""
    logits = np.zeros_like(counts)
    losses = [loss(logits, counts)]
    for _ in range(steps):
        logits = logits - learning_rate * gradient(logits, counts)
        losses.append(loss(logits, counts))
    return logits, losses


def loss_floor(counts):
    """The lowest training loss this kind of model can reach: predict exactly the observed frequencies."""
    seen = counts.sum(axis=1, keepdims=True)
    freq = np.divide(counts, seen, out=np.zeros_like(counts), where=seen > 0)
    used = counts > 0
    return float(-(counts[used] * np.log(freq[used])).sum() / counts.sum())
