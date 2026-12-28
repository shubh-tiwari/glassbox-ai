"""Byte-pair encoding: learn which bytes belong together, cut text into tokens, and put it back together.

Fill in every TODO, then run pytest.
A merge is a pair of token numbers. Bytes are 0 to 255, so merges[0] makes token 256, merges[1] token 257, and so on.
"""

import re
from collections import Counter  # noqa: F401 (you will need it)

# A word with the space before it, a number, other signs, or spaces. The pieces add up to the text again. Given.
PIECE = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def split(text):
    """Cut text into pieces. No token may reach across two of them. Given."""
    return PIECE.findall(text)


def count_pairs(words):
    """How often does each pair of neighbours appear? Returns a dict from (left, right) to a count.

    words is a list of (ids, times): the tokens of one piece, and how often that piece appears in the text.
    """
    # TODO 1. zip(ids, ids[1:]) gives the neighbours. Every pair counts `times` times.
    raise NotImplementedError("count_pairs")


def merge(ids, pair, new):
    """Replace every appearance of the pair by the token `new`, from left to right. Returns a new list.

    In a row of three equal tokens, the first two are joined: merge([7, 7, 7], (7, 7), 300) is [300, 7].
    """
    # TODO 2.
    raise NotImplementedError("merge")


def train(text, merges):
    """Learn up to `merges` merges from the text. Returns them as a list of pairs, in order.

    Always take the most frequent pair. If several are equally frequent, take the one with the smallest numbers.
    Stop early when no pair appears at least twice.
    """
    # TODO 3. Count equal pieces only once: Counter(split(text)). list(piece.encode()) gives the bytes.
    # TODO 4. min(counts, key=...) with a key that puts high counts first, then small pairs.
    raise NotImplementedError("train")


def encode(text, merges):
    """The tokens of a text. In every piece, apply the merges in the order they were learned."""
    # TODO 5. Going through all merges for every piece is slow with 100,000 of them. Instead, look at the pairs
    #         that are there, and join the one that was learned first. Repeat until none of them is a merge.
    raise NotImplementedError("encode")


def decode(ids, merges):
    """The text of the tokens. A model may stop in the middle of a letter: show what is left of it as "\ufffd"."""
    # TODO 6. Build the bytes of every token from its two parts, in order. Join them all, and decode only once:
    #         a letter can be spread over several tokens. bytes.decode has an option for broken letters.
    raise NotImplementedError("decode")


def encode_chat(messages, merges, special):
    """The tokens of a chat: for every message the token of its role, then its text, then the token "end".

    messages is a list of (role, text). special maps "system", "user", "assistant" and "end" to token numbers.
    Whatever a user types, it must never turn into one of these numbers.
    """
    # TODO 7. Add the special tokens as numbers. Never write them into the text.
    raise NotImplementedError("encode_chat")
