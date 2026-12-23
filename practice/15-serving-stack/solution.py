"""The parts in front of a fleet of LLM servers: a rate limiter, a prefix cache, a load balancer and a sizing sum.

Reference answer. Tokens are ints, times are seconds.
"""

import math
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
        self.level = min(self.burst, self.level + (now - self.updated) * self.rate)
        self.updated = now
        if self.level < 1:
            return False
        self.level -= 1
        return True


def block_keys(tokens, size):
    """One key for each full block of `size` tokens. Leftover tokens at the end get no key.

    A key must depend on the block and on everything before it, because the cached keys and values do.
    Chain them: key = hash((previous key, tuple of the block's tokens)), starting from None.
    """
    keys, key = [], None
    for start in range(0, len(tokens) - size + 1, size):
        key = hash((key, tuple(tokens[start : start + size])))
        keys.append(key)
    return keys


class PrefixCache:
    """Which blocks of earlier prompts a server still holds. When full, it drops the least recently used."""

    def __init__(self, capacity, size=4):
        self.capacity, self.size = capacity, size
        self.blocks = OrderedDict()  # oldest first

    def match(self, tokens):
        """How many tokens at the start of this prompt are cached. Changes nothing."""
        found = 0
        for key in block_keys(tokens, self.size):
            if key not in self.blocks:
                break
            found += self.size
        return found

    def add(self, tokens):
        """Remember this prompt. All its blocks become the most recently used, the first block most of all.

        The first block matters most: without it, no later block of the same prompt can be reached.
        """
        for key in reversed(block_keys(tokens, self.size)):
            self.blocks[key] = True
            self.blocks.move_to_end(key)
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)


def pick_server(servers, tokens, slack):
    """Choose a server for a prompt. servers is a list of dicts with "cache" (a PrefixCache) and "running" (a count).

    Prefer the most cached tokens, but only among servers with at most `slack` more requests than the least busy.
    Break ties by the fewest running, then by the lowest index. Returns the index.
    """
    least = min(s["running"] for s in servers)
    allowed = [i for i, s in enumerate(servers) if s["running"] <= least + slack]
    return min(allowed, key=lambda i: (-servers[i]["cache"].match(tokens), servers[i]["running"], i))


def gpus_needed(per_second, read_tokens, output_tokens, batch, step_ms, read_ms, write_ms, headroom):
    """How many GPUs a steady load needs.

    One request uses a GPU for: its prompt tokens x read_ms, plus its output tokens x write_ms,
    plus its share of the fixed step time, output tokens x step_ms / batch.
    headroom 0.2 keeps 20% of every GPU free. Round up.
    """
    ms = read_tokens * read_ms + output_tokens * (write_ms + step_ms / batch)
    return math.ceil(per_second * ms / 1000 / (1 - headroom))
