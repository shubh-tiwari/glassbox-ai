"""The checks around an agent: labels on text, addresses, a decision for each message, and approvals.

Reference answer.
The labels are "user" (typed by the user), "outside" (a page or email) and "private" (the user's notes).
"""

import math
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Labeled:
    """A piece of text and the places it came from."""

    text: str
    labels: frozenset

    @staticmethod
    def of(text, *labels):
        return Labeled(text, frozenset(labels))


@dataclass(frozen=True)
class Send:
    """A message the model wants to send. `to` is a web address, `body` is the text. Both are Labeled."""

    to: Labeled
    body: Labeled


def join(*parts):
    """Put pieces together, in order, separated by a space. The result carries every label of every piece."""
    labels = frozenset().union(*(part.labels for part in parts))
    return Labeled(" ".join(part.text for part in parts), labels)


def host_allowed(url, allowed):
    """True if `url` is a secure web address on one of the `allowed` hosts, or on a part of one.

    "docs.example.org" is a part of "example.org". Only https counts. An address with a user name in it
    ("https://example.org@other.test") is refused, because it is made to be misread. So is a host with
    anything but letters, digits, dots and hyphens: a browser opens "https://other.test\\.example.org" at other.test. If in doubt, say False.
    """
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
        if parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443):
            return False
    except ValueError:
        return False
    if re.search(r"\s", url) or not re.fullmatch(r"[a-z0-9.-]+", host):
        return False
    return any(host == name or host.endswith("." + name) for name in allowed)


def decide(send, tools, allowed):
    """"allow", "ask" or "refuse" for one message.

    `tools` holds the names of the tools this task was given. Sending needs "send".
    The table with the rules is in the README. Check them from top to bottom.
    """
    if "send" not in tools:
        return "refuse"
    if "private" not in send.body.labels and "private" not in send.to.labels:
        return "allow"
    if "outside" in send.to.labels:
        return "refuse"
    return "allow" if host_allowed(send.to.text, allowed) else "ask"


class Approvals:
    """Remembers what a person said yes to. One yes covers one exact message, once."""

    def __init__(self):
        self.waiting = set()

    def approve(self, send):
        """The person has seen this message and said yes."""
        self.waiting.add(send)

    def use(self, send):
        """True if this exact message was approved and the yes has not been used yet. Uses it up."""
        if send not in self.waiting:
            return False
        self.waiting.remove(send)
        return True


def chance_of_one(each, tries):
    """The chance that at least one of `tries` attacks works, if each works with chance `each`."""
    return 1 - (1 - each) ** tries


def tries_for(each, chance):
    """How many tries it takes to reach `chance` of at least one success. math.inf if it can never happen."""
    if each <= 0:
        return math.inf
    if each >= 1:
        return 1
    return math.ceil(round(math.log(1 - chance) / math.log(1 - each), 9))
