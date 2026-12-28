"""Long-context attention: who may look at whom, how far a fact travels, and a cache that forgets.

Reference answer.
Tokens are numbered from 0. A mask is a square array of booleans: mask[q, k] says whether token q looks at token k.
"""

import numpy as np


def layer_mask(length, window=None, stride=1, shared=()):
    """The mask of one layer. No token ever looks ahead.

    window=None: every token sees all tokens before it, and itself.
    Otherwise it sees `window` tokens: itself and the ones 1, 2, ... times `stride` before it.
    shared: numbers of tokens that see everything before them, and that every later token sees.
    """
    back = np.arange(length)[:, None] - np.arange(length)
    mask = back >= 0
    if window is None:
        return mask
    near = (back % stride == 0) & (back < window * stride)
    shared = list(shared)
    near[shared, :] = True
    near[:, shared] = True
    return near & mask


def stops(masks, fact):
    """In how few looks does the fact at token `fact` get to each token? masks: one per layer, in order.

    Returns an array with 0 for the fact itself and np.inf for tokens that it does not reach. In every layer, a token
    keeps what it knows, and may learn the fact from one token that it looks at. That counts as one stop.
    """
    know = np.full(len(masks[0]), np.inf)
    know[fact] = 0
    for mask in masks:
        know = np.minimum(know, np.where(mask, know, np.inf).min(axis=1) + 1)
    return know


def share_left(masks, fact):
    """How much of each token's numbers stems from the fact after all layers, if all looks count the same?

    In every layer, half of a token's numbers passes by, and half is the mean of all tokens that it looks at.
    """
    share = np.zeros(len(masks[0]))
    share[fact] = 1
    for mask in masks:
        share = (share + mask @ share / mask.sum(axis=1)) / 2
    return share


def attend(queries, keys, values, mask):
    """Attention with a mask. queries and keys are (tokens, d), values (tokens, v). Returns (tokens, v).

    Scores are q . k / sqrt(d). Tokens outside the mask must get a weight of exactly 0, and the rest add up to 1.
    """
    scores = queries @ keys.T / np.sqrt(keys.shape[1])
    scores = np.where(mask, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True) @ values


class RollingCache:
    """Keys and values of a window layer. It has room for `window` tokens and never takes more memory.

    A new token goes to place (number of tokens so far) % window. So it overwrites the oldest one once all are used.
    """

    def __init__(self, window, d, v):
        self.keys = np.zeros((window, d))
        self.values = np.zeros((window, v))
        self.seen = 0  # tokens so far

    def step(self, query, key, value):
        """A new token arrives: store its key and value, then return what its query reads (an array of length v).

        Must give the same numbers as the last row of attend with layer_mask(length, window).
        """
        window = len(self.keys)
        place = self.seen % window
        self.keys[place], self.values[place] = key, value
        self.seen += 1
        n = min(self.seen, window)
        return attend(query[None], self.keys[:n], self.values[:n], np.ones((1, n), dtype=bool))[0]


def cache_bytes(length, windows, heads=8, size=128, number_bytes=2):
    """Bytes of keys and values for a text. windows has one entry per layer: its window, or None for a full layer.

    Every token has `heads` keys and as many values, each with `size` numbers.
    """
    tokens = sum(length if window is None else min(window, length) for window in windows)
    return tokens * 2 * heads * size * number_bytes
