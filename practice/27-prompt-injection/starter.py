"""The checks around an agent: labels on text, addresses, a decision for each message, and approvals.

Fill in every TODO, then run pytest.
The labels are "user" (typed by the user), "outside" (a page or email) and "private" (the user's notes).
"""

import math  # noqa: F401 (you will need it)
from dataclasses import dataclass
from urllib.parse import urlsplit  # noqa: F401 (you will need it)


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
    # TODO 1. frozenset().union(a, b, c) merges sets.
    raise NotImplementedError("join")


def host_allowed(url, allowed):
    """True if `url` is a secure web address on one of the `allowed` hosts, or on a part of one.

    "docs.example.org" is a part of "example.org". Only https counts. An address with a user name in it
    ("https://example.org@other.test") is refused, because it is made to be misread. So is a host with
    anything but letters, digits, dots and hyphens: a browser opens "https://other.test\\.example.org" at other.test. If in doubt, say False.
    """
    # TODO 2. urlsplit(url) has .scheme, .username, .hostname (already in lower case) and .port.
    #         It raises ValueError for some broken addresses. Ports other than 443 are refused.
    #         urlsplit does not check which characters the host has, and it silently drops tabs and line breaks.
    #         Refuse any address with white space, and any host with odd characters.
    # TODO 3. Compare the whole host, or its end including the dot. A final dot ("example.org.") changes nothing.
    raise NotImplementedError("host_allowed")


def decide(send, tools, allowed):
    """"allow", "ask" or "refuse" for one message.

    `tools` holds the names of the tools this task was given. Sending needs "send".
    The table with the rules is in the README. Check them from top to bottom.
    """
    # TODO 4. A message is private if its body carries that label. The address can carry it too:
    #         data can be hidden inside a link.
    # TODO 5. Everything else follows the table.
    raise NotImplementedError("decide")


class Approvals:
    """Remembers what a person said yes to. One yes covers one exact message, once."""

    def __init__(self):
        self.waiting = set()

    def approve(self, send):
        """The person has seen this message and said yes."""
        # TODO 6. A Send can be put in a set: two are equal if the address, text and labels all are.
        raise NotImplementedError("approve")

    def use(self, send):
        """True if this exact message was approved and the yes has not been used yet. Uses it up."""
        # TODO 7.
        raise NotImplementedError("use")


def chance_of_one(each, tries):
    """The chance that at least one of `tries` attacks works, if each works with chance `each`."""
    # TODO 8. It is easier to start from the chance that all of them fail.
    raise NotImplementedError("chance_of_one")


def tries_for(each, chance):
    """How many tries it takes to reach `chance` of at least one success. math.inf if it can never happen."""
    # TODO 9. Solve chance_of_one(each, n) = chance for n, with logarithms, and round up.
    #         Use round(x, 9) first, so that 2.000000001 does not become 3. Take care of 0 and 1.
    raise NotImplementedError("tries_for")
