"""From logits to one chosen token: temperature, top-k, top-p, and the draw. Reference answer."""

import numpy as np


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Probabilities from logits. Lower temperature sharpens, higher flattens."""
    scaled = np.asarray(logits, dtype=float) / temperature
    e = np.exp(scaled - scaled.max())  # subtract the max so large logits cannot overflow
    return e / e.sum()


def ranked(probs: np.ndarray) -> np.ndarray:
    """Token indices from most to least likely. Ties keep the lower index first."""
    return np.argsort(-probs, kind="stable")


def top_k(probs: np.ndarray, k: int) -> np.ndarray:
    """Keep the k most likely tokens, zero the rest, renormalize."""
    kept = np.zeros_like(probs)
    best = ranked(probs)[:k]
    kept[best] = probs[best]
    return kept / kept.sum()


def top_p(probs: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest set of most likely tokens whose probability reaches p, renormalize."""
    kept = np.zeros_like(probs)
    total = 0.0
    for i in ranked(probs):
        kept[i] = probs[i]
        total += probs[i]
        if total >= p - 1e-12:
            break
    return kept / kept.sum()


def sample(probs: np.ndarray, u: float) -> int:
    """Pick a token from a uniform random number u in [0, 1): the first token whose running total exceeds u."""
    total = 0.0
    last = 0
    for i, prob in enumerate(probs):
        if prob <= 0:
            continue
        total += prob
        last = i
        if u < total:
            return i
    return last


def next_token_probs(logits, temperature: float = 1.0, k: int | None = None, p: float = 1.0) -> np.ndarray:
    """The usual order: temperature, then top-k, then top-p."""
    probs = softmax(logits, temperature)
    if k is not None:
        probs = top_k(probs, k)
    return top_p(probs, p)
