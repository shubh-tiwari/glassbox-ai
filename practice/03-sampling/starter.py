"""From logits to one chosen token: temperature, top-k, top-p, and the draw. Fill in every TODO, then run pytest."""

import numpy as np


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Probabilities from logits. Lower temperature sharpens, higher flattens."""
    # TODO 1. Divide the logits by the temperature.
    # TODO 2. Subtract the maximum, exponentiate, normalize.
    raise NotImplementedError("softmax")


def ranked(probs: np.ndarray) -> np.ndarray:
    """Token indices from most to least likely. Ties keep the lower index first."""
    return np.argsort(-probs, kind="stable")


def top_k(probs: np.ndarray, k: int) -> np.ndarray:
    """Keep the k most likely tokens, zero the rest, renormalize."""
    # TODO 3. Keep the probabilities of the k best tokens (use ranked), zero the rest, renormalize.
    raise NotImplementedError("top_k")


def top_p(probs: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest set of most likely tokens whose probability reaches p, renormalize."""
    # TODO 4. Walk the tokens from most to least likely, keeping each one,
    #         and stop as soon as the kept probability reaches p. Renormalize.
    raise NotImplementedError("top_p")


def sample(probs: np.ndarray, u: float) -> int:
    """Pick a token from a uniform random number u in [0, 1): the first token whose running total exceeds u."""
    # TODO 5. Add up probabilities in order; return the first index whose running total exceeds u.
    #         Skip tokens with probability 0.
    raise NotImplementedError("sample")


def next_token_probs(logits, temperature: float = 1.0, k: int | None = None, p: float = 1.0) -> np.ndarray:
    """The usual order: temperature, then top-k, then top-p."""
    probs = softmax(logits, temperature)
    if k is not None:
        probs = top_k(probs, k)
    return top_p(probs, p)
