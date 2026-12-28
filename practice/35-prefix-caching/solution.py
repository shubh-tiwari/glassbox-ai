"""Prefix caching: chained block keys, a store that forgets the right blocks first, and routing.

Reference answer.
A prompt is a list of token numbers. A key is the hash of a block, and it depends on everything before the block.
"""

import hashlib
from collections import OrderedDict


def digest(text):
    """The hash of a text. Given."""
    return hashlib.sha256(text.encode()).hexdigest()


def block_keys(tokens, block, salt=""):
    """The keys of all full blocks, in order. Tokens after the last full block get no key.

    key of a block = digest(f"{key before}|{tokens of the block, joined by commas}")
    The first block uses the salt as the key before it. Give every customer their own salt, and they share nothing.
    """
    keys, before = [], salt
    for start in range(0, len(tokens) - block + 1, block):
        before = digest(f"{before}|{','.join(map(str, tokens[start : start + block]))}")
        keys.append(before)
    return keys


class BlockStore:
    """Holds at most `room` blocks. Only the keys matter here; a real store keeps the keys and values as well."""

    def __init__(self, room):
        self.room = room
        self.users = OrderedDict()  # key -> number of requests using the block; least recently used first

    def match(self, keys):
        """How many blocks from the start are stored? Stop at the first one that is missing."""
        for n, key in enumerate(keys):
            if key not in self.users:
                return n
        return len(keys)

    def take(self, keys):
        """A request starts to use these blocks. Store the missing ones, in order. Returns how many are stored now.

        Every stored block gets one more user. If there is no room, drop the least recently used block without
        users. If all have users, stop: the rest is not stored.
        In the end, mark the blocks of this request as just used, the last block first. So the first block of a
        chain always leaves after the ones that build on it.
        """
        done = self.match(keys)
        for key in keys[:done]:
            self.users[key] += 1
        for key in keys[done:]:
            if len(self.users) >= self.room and not self._drop_one():
                break
            self.users[key] = 1
            done += 1
        for key in reversed(keys[:done]):
            self.users.move_to_end(key)
        return done

    def _drop_one(self):
        key = next((k for k, users in self.users.items() if users == 0), None)
        if key is None:
            return False
        del self.users[key]
        return True

    def release(self, keys):
        """The request is over. `keys` are the blocks that take said are stored. They stay until room is needed."""
        for key in keys:
            self.users[key] -= 1


def tokens_to_read(prompt, matched, block):
    """How many prompt tokens are left to read, with `matched` blocks reused?

    At least one, even if everything matches: the first token of the answer comes out of reading the last one.
    """
    return max(1, prompt - matched * block)


def first_token_seconds(prompt, matched, block, speed, waiting=0.0):
    """Seconds until the first token: the line in front, then reading at `speed` tokens per second."""
    return waiting + tokens_to_read(prompt, matched, block) / speed


def prompt_price(prompt, matched, block, price, reused_share=0.1):
    """Price of a prompt. A token that is read costs `price`, a reused one costs `reused_share` of that."""
    read = tokens_to_read(prompt, matched, block)
    return price * (read + (prompt - read) * reused_share)


def choose_server(matches, waits, patience):
    """The number of the server for a request.

    matches: how many blocks of the prompt each server has. waits: seconds until each server is free.
    Take the best match; among equals, the shortest wait, then the lower number. But if its wait is more than
    `patience` seconds longer than the shortest wait of all, take the server with the shortest wait instead.
    """
    servers = range(len(matches))
    best = min(servers, key=lambda s: (-matches[s], waits[s]))
    quiet = min(servers, key=lambda s: waits[s])
    return quiet if waits[best] - waits[quiet] > patience else best


def first_difference(a, b):
    """Where two prompts stop being the same: the place of the first token that differs, or None if they are equal.

    If one is the start of the other, it is the length of the shorter one. This finds the date at the top.
    """
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
