"""Byte-pair encoding: learn which bytes belong together, cut text into tokens, and put it back together.

Reference answer.
A merge is a pair of token numbers. Bytes are 0 to 255, so merges[0] makes token 256, merges[1] token 257, and so on.
"""

import re
from collections import Counter

# A word with the space before it, a number, other signs, or spaces. The pieces add up to the text again. Given.
PIECE = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def split(text):
    """Cut text into pieces. No token may reach across two of them. Given."""
    return PIECE.findall(text)


def count_pairs(words):
    """How often does each pair of neighbours appear? Returns a dict from (left, right) to a count.

    words is a list of (ids, times): the tokens of one piece, and how often that piece appears in the text.
    """
    counts = Counter()
    for ids, times in words:
        for pair in zip(ids, ids[1:]):
            counts[pair] += times
    return dict(counts)


def merge(ids, pair, new):
    """Replace every appearance of the pair by the token `new`, from left to right. Returns a new list.

    In a row of three equal tokens, the first two are joined: merge([7, 7, 7], (7, 7), 300) is [300, 7].
    """
    out = []
    i = 0
    while i < len(ids):
        if tuple(ids[i : i + 2]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text, merges):
    """Learn up to `merges` merges from the text. Returns them as a list of pairs, in order.

    Always take the most frequent pair. If several are equally frequent, take the one with the smallest numbers.
    Stop early when no pair appears at least twice.
    """
    words = [(list(piece.encode()), times) for piece, times in Counter(split(text)).items()]
    learned = []
    while len(learned) < merges:
        counts = count_pairs(words)
        if not counts:
            break
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        if counts[best] < 2:
            break
        new = 256 + len(learned)
        learned.append(best)
        words = [(merge(ids, best, new), times) for ids, times in words]
    return learned


def encode(text, merges):
    """The tokens of a text. In every piece, apply the merges in the order they were learned."""
    rank = {pair: i for i, pair in enumerate(merges)}
    out = []
    for piece in split(text):
        ids = list(piece.encode())
        while len(ids) > 1:
            first = min(zip(ids, ids[1:]), key=lambda pair: rank.get(pair, len(rank)))
            if first not in rank:
                break
            ids = merge(ids, first, 256 + rank[first])
        out += ids
    return out


def decode(ids, merges):
    """The text of the tokens. A model may stop in the middle of a letter: show what is left of it as "\ufffd"."""
    parts = [bytes([i]) for i in range(256)]
    for left, right in merges:
        parts.append(parts[left] + parts[right])
    return b"".join(parts[i] for i in ids).decode(errors="replace")


def encode_chat(messages, merges, special):
    """The tokens of a chat: for every message the token of its role, then its text, then the token "end".

    messages is a list of (role, text). special maps "system", "user", "assistant" and "end" to token numbers.
    Whatever a user types, it must never turn into one of these numbers.
    """
    out = []
    for role, text in messages:
        out += [special[role], *encode(text, merges), special["end"]]
    return out
