"""Rotary position embeddings (RoPE): speeds, turning, scores, a cache, and longer texts.

Fill in every TODO, then run pytest. A vector is a list of numbers, taken in pairs: (v[0], v[1]), (v[2], v[3]), and so on.
"""

import math  # noqa: F401 (you will need it)


def speeds(dim, base=10_000):
    """How far each pair turns per position, in radians: base ** (-2i / dim) for pair i = 0, 1, …"""
    # TODO 1. One speed per pair, so dim // 2 of them. The first is always 1.
    raise NotImplementedError("speeds")


def turn(vector, position, speed):
    """Turn every pair of the vector by position × its speed, and return the new vector.

    A pair (x, y) turned by an angle a becomes (x·cos a − y·sin a, x·sin a + y·cos a).
    """
    # TODO 2. Go through the pairs. Each has its own speed, and all share the position.
    raise NotImplementedError("turn")


def score(query, q_position, key, k_position, speed):
    """Turn the query and the key by their own positions, then take the dot product."""
    # TODO 3. Two calls to turn, then multiply and add up.
    raise NotImplementedError("score")


class KeyCache:
    """Keeps the turned keys of earlier tokens, so that each key is turned only once."""

    def __init__(self, speed):
        self.speed = speed
        self.keys = []

    def add(self, new_keys):
        """Turn the new keys and store them. Positions carry on from what is already stored."""
        # TODO 4. If 5 keys are stored, the next one stands at position 5, not 0.
        raise NotImplementedError("add")

    def scores(self, query):
        """Scores of the newest token's query against every stored key, its own included."""
        # TODO 5. Which position does the newest token have? The stored keys are already turned.
        raise NotImplementedError("scores")


def stretch(speed, trained, factor):
    """Speeds for texts `factor` times longer than the `trained` length.

    A pair that made at least one full turn (2π) in training has seen every angle: keep its speed.
    Slow the others down by `factor`, so that the longer text stays within the angles they know.
    """
    # TODO 6. How far did each pair turn over the whole trained length?
    raise NotImplementedError("stretch")
