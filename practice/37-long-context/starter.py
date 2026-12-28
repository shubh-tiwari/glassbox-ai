"""Long-context attention: who may look at whom, how far a fact travels, and a cache that forgets.

Fill in every TODO, then run pytest.
Tokens are numbered from 0. A mask is a square array of booleans: mask[q, k] says whether token q looks at token k.
"""

import numpy as np


def layer_mask(length, window=None, stride=1, shared=()):
    """The mask of one layer. No token ever looks ahead.

    window=None: every token sees all tokens before it, and itself.
    Otherwise it sees `window` tokens: itself and the ones 1, 2, ... times `stride` before it.
    shared: numbers of tokens that see everything before them, and that every later token sees.
    """
    # TODO 1. back = np.arange(length)[:, None] - np.arange(length) says how far k lies behind q.
    # TODO 2. Shared tokens fill a row and a column. The part ahead must stay empty.
    raise NotImplementedError("layer_mask")


def stops(masks, fact):
    """In how few looks does the fact at token `fact` get to each token? masks: one per layer, in order.

    Returns an array with 0 for the fact itself and np.inf for tokens that it does not reach. In every layer, a token
    keeps what it knows, and may learn the fact from one token that it looks at. That counts as one stop.
    """
    # TODO 3. np.where(mask, know, np.inf).min(axis=1) finds the best token to read from.
    #         All tokens read at the same time: use the values from before the layer.
    raise NotImplementedError("stops")


def share_left(masks, fact):
    """How much of each token's numbers stems from the fact after all layers, if all looks count the same?

    In every layer, half of a token's numbers passes by, and half is the mean of all tokens that it looks at.
    """
    # TODO 4. Start with 1 at the fact and 0 elsewhere. mask / mask.sum(...) gives equal weights.
    raise NotImplementedError("share_left")


def attend(queries, keys, values, mask):
    """Attention with a mask. queries and keys are (tokens, d), values (tokens, v). Returns (tokens, v).

    Scores are q . k / sqrt(d). Tokens outside the mask must get a weight of exactly 0, and the rest add up to 1.
    """
    # TODO 5. Set scores outside the mask to -np.inf before the softmax. Subtract the largest score of each row first.
    raise NotImplementedError("attend")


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
        # TODO 6. Before the cache is full, only the first places hold tokens. The order in the cache does not
        #         matter, because attention only adds up.
        raise NotImplementedError("step")


def cache_bytes(length, windows, heads=8, size=128, number_bytes=2):
    """Bytes of keys and values for a text. windows has one entry per layer: its window, or None for a full layer.

    Every token has `heads` keys and as many values, each with `size` numbers.
    """
    # TODO 7. A window layer never keeps more than its window, and never more than the text has.
    raise NotImplementedError("cache_bytes")
