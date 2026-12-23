"""The parts in front of a fleet of LLM servers: a rate limiter, a prefix cache, a load balancer and a sizing sum.

Fill in every TODO, then run pytest. Tokens are ints, times are seconds.
"""

import math  # noqa: F401 (you will need it)
from collections import OrderedDict


class TokenBucket:
    """Rate limiter: on average `rate` requests per second, with bursts of up to `burst`.

    The bucket starts full. It refills at `rate` per second, never above `burst`, and each request takes one token.
    """

    def __init__(self, rate, burst):
        self.rate, self.burst = rate, burst
        self.level = float(burst)
        self.updated = 0.0

    def allow(self, now):
        """True if a request at time `now` may pass. A refused request takes nothing."""
        # TODO 1. Refill: add (now - self.updated) · self.rate, but never go above self.burst. Remember `now`.
        # TODO 2. If less than one token is left, refuse. Otherwise take one and allow.
        raise NotImplementedError("allow")


def block_keys(tokens, size):
    """One key for each full block of `size` tokens. Leftover tokens at the end get no key.

    A key must depend on the block and on everything before it, because the cached keys and values do.
    Chain them: key = hash((previous key, tuple of the block's tokens)), starting from None.
    """
    # TODO 3. Walk over the full blocks. Chain each key to the one before it.
    raise NotImplementedError("block_keys")


class PrefixCache:
    """Which blocks of earlier prompts a server still holds. When full, it drops the least recently used."""

    def __init__(self, capacity, size=4):
        self.capacity, self.size = capacity, size
        self.blocks = OrderedDict()  # oldest first

    def match(self, tokens):
        """How many tokens at the start of this prompt are cached. Changes nothing."""
        # TODO 4. Count blocks from the start, and stop at the first one that is missing.
        raise NotImplementedError("match")

    def add(self, tokens):
        """Remember this prompt. All its blocks become the most recently used, the first block most of all.

        The first block matters most: without it, no later block of the same prompt can be reached.
        """
        # TODO 5. Go through the keys from last to first. Put each at the end of self.blocks.
        # TODO 6. While there are too many, drop the oldest: self.blocks.popitem(last=False).
        raise NotImplementedError("add")


def pick_server(servers, tokens, slack):
    """Choose a server for a prompt. servers is a list of dicts with "cache" (a PrefixCache) and "running" (a count).

    Prefer the most cached tokens, but only among servers with at most `slack` more requests than the least busy.
    Break ties by the fewest running, then by the lowest index. Returns the index.
    """
    # TODO 7. Leave out servers that are too busy.
    # TODO 8. Of the rest, take the best by cached tokens, then running, then index.
    raise NotImplementedError("pick_server")


def gpus_needed(per_second, read_tokens, output_tokens, batch, step_ms, read_ms, write_ms, headroom):
    """How many GPUs a steady load needs.

    One request uses a GPU for: its prompt tokens x read_ms, plus its output tokens x write_ms,
    plus its share of the fixed step time, output tokens x step_ms / batch.
    headroom 0.2 keeps 20% of every GPU free. Round up.
    """
    # TODO 9. Work out the milliseconds one request uses, then the GPUs for per_second of them.
    # TODO 10. Allow for headroom, and round up.
    raise NotImplementedError("gpus_needed")
