"""Rotary position embeddings (RoPE): speeds, turning, scores, a cache, and longer texts.

Reference answer. A vector is a list of numbers, taken in pairs: (v[0], v[1]), (v[2], v[3]), and so on.
"""

import math


def speeds(dim, base=10_000):
    """How far each pair turns per position, in radians: base ** (-2i / dim) for pair i = 0, 1, …"""
    return [base ** (-2 * i / dim) for i in range(dim // 2)]


def turn(vector, position, speed):
    """Turn every pair of the vector by position × its speed, and return the new vector.

    A pair (x, y) turned by an angle a becomes (x·cos a − y·sin a, x·sin a + y·cos a).
    """
    out = []
    for i, w in enumerate(speed):
        x, y = vector[2 * i], vector[2 * i + 1]
        c, s = math.cos(position * w), math.sin(position * w)
        out += [x * c - y * s, x * s + y * c]
    return out


def score(query, q_position, key, k_position, speed):
    """Turn the query and the key by their own positions, then take the dot product."""
    q, k = turn(query, q_position, speed), turn(key, k_position, speed)
    return sum(a * b for a, b in zip(q, k))


class KeyCache:
    """Keeps the turned keys of earlier tokens, so that each key is turned only once."""

    def __init__(self, speed):
        self.speed = speed
        self.keys = []

    def add(self, new_keys):
        """Turn the new keys and store them. Positions carry on from what is already stored."""
        for key in new_keys:
            self.keys.append(turn(key, len(self.keys), self.speed))

    def scores(self, query):
        """Scores of the newest token's query against every stored key, its own included."""
        q = turn(query, len(self.keys) - 1, self.speed)
        return [sum(a * b for a, b in zip(q, k)) for k in self.keys]


def stretch(speed, trained, factor):
    """Speeds for texts `factor` times longer than the `trained` length.

    A pair that made at least one full turn (2π) in training has seen every angle: keep its speed.
    Slow the others down by `factor`, so that the longer text stays within the angles they know.
    """
    return [w if w * trained >= 2 * math.pi else w / factor for w in speed]
