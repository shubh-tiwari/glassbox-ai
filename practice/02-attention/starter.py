"""Scaled dot-product attention, and an attention head built by hand. Fill in every TODO, then run pytest."""

import math

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis. Rows that contain -inf simply get 0 there."""
    # TODO 1. Subtract each row's maximum, exponentiate, divide by the row's sum.
    raise NotImplementedError("softmax")


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True):
    """One attention head over one sequence.

    q, k are [T, D]; v is [T, Dv]. Returns (weights [T, T], output [T, Dv]).
    Row i of `weights` says how much token i takes from every token.
    """
    # TODO 2. scores = q · kᵀ ÷ √D
    # TODO 3. If causal, set scores to -inf wherever a token would look ahead (np.tri helps).
    # TODO 4. weights = softmax(scores); output = weights · v. Return both.
    raise NotImplementedError("attention")


def previous_token_head(tokens: int, strength: float, dim: int = 8):
    """Queries and keys, written by hand, that make every token attend to the one before it.

    The key of token j is a one-hot vector marking position j.
    The query of token i points at position i - 1, scaled by `strength`.
    Token 0 has no previous token, so its query is all zeros.
    Returns (q, k), both [tokens, dim].
    """
    # TODO 5. Give token j a one-hot key at position j.
    # TODO 6. Give token i (for i > 0) a query that points at position i - 1, scaled by strength.
    raise NotImplementedError("previous_token_head")
