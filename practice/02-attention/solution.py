"""Scaled dot-product attention, and an attention head built by hand. Reference answer."""

import math

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis. Rows that contain -inf simply get 0 there."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True):
    """One attention head over one sequence.

    q, k are [T, D]; v is [T, Dv]. Returns (weights [T, T], output [T, Dv]).
    Row i of `weights` says how much token i takes from every token.
    """
    tokens, dim = q.shape
    scores = q @ k.T / math.sqrt(dim)
    if causal:
        allowed = np.tri(tokens, dtype=bool)  # token i may look at tokens 0..i
        scores = np.where(allowed, scores, -np.inf)
    weights = softmax(scores)
    return weights, weights @ v


def previous_token_head(tokens: int, strength: float, dim: int = 8):
    """Queries and keys, written by hand, that make every token attend to the one before it.

    The key of token j is a one-hot vector marking position j.
    The query of token i points at position i - 1, scaled by `strength`.
    Token 0 has no previous token, so its query is all zeros.
    Returns (q, k), both [tokens, dim].
    """
    k = np.zeros((tokens, dim))
    q = np.zeros((tokens, dim))
    for i in range(tokens):
        k[i, i] = 1.0
        if i > 0:
            q[i, i - 1] = strength
    return q, k
