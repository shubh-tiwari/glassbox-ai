"""Rate limiting: three ways to count, a budget of work, many threads, and a polite client.

Fill in every TODO, then run pytest. Nothing here sleeps or looks at a clock: the time is always an argument, so every test runs at once.
"""

import math  # noqa: F401 (you will need it)
import random
import threading


class FixedWindow:
    """At most `limit` in every window [0, window), [window, 2 * window) and so on. Remembers two numbers."""

    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.number = 0  # which window the count belongs to
        self.count = 0

    def ask(self, now, need=1):
        """May a request that needs `need` pass now? Returns (True, 0) and counts it, or (False, seconds to wait).

        A refused request is not counted. The wait is math.inf if it can never fit.
        """
        # TODO 1. now // window is the number of the window. In a new one the count starts at zero.
        raise NotImplementedError("FixedWindow.ask")


class SlidingWindow:
    """At most `limit` in any stretch of `window` seconds. Remembers every request it let in."""

    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.log = []  # (time, need), oldest first

    def ask(self, now, need=1):
        """Same as above. A request from exactly `window` seconds ago no longer counts.

        The wait: until enough of the oldest ones have dropped out.
        """
        # TODO 2. Forget what is too old. Do not let the log grow forever.
        # TODO 3. If it does not fit, walk through the log from the oldest and add up what comes free.
        raise NotImplementedError("SlidingWindow.ask")


def sliding_estimate(before, now, along):
    """A sliding window from two counts: the last full window and the current one.

    along: how much of the current window has passed, from 0 to 1. Assume the last window was filled evenly.
    """
    # TODO 4. One line.
    raise NotImplementedError("sliding_estimate")


class TokenBucket:
    """Holds up to `size` tokens and fills by `rate` a second. Starts full. Many threads may use one bucket."""

    def __init__(self, rate, size):
        self.rate, self.size = rate, size
        self.tokens = size
        self.at = 0  # when self.tokens was right
        self.lock = threading.Lock()

    def ask(self, now, need=1):
        """Same as above. The wait: until enough tokens have dripped in.

        Allow for rounding: a request that misses 1e-9 tokens passes.
        """
        # TODO 5. No background job fills the bucket. Work out what dripped in since self.at.
        # TODO 6. Clocks of different servers disagree a little: if `now` is before self.at, nothing dripped in,
        #         and self.at must not go back.
        # TODO 7. Checking and taking must be one step: `with self.lock:` around both.
        raise NotImplementedError("TokenBucket.ask")

    def give_back(self, now, amount):
        """Return tokens that were not used. The bucket never holds more than `size`."""
        # TODO 8. Let it drip up to `now` first, then add.
        raise NotImplementedError("TokenBucket.give_back")


class Budget:
    """Limits the tokens of a language model, with one bucket for each user."""

    def __init__(self, rate, size):
        self.rate, self.size = rate, size
        self.buckets = {}

    def begin(self, user, now, prompt, most):
        """A call starts: `prompt` tokens go in and at most `most` come out. Reserve both. Returns what ask returns.

        A user who was never seen before gets a full bucket of their own, as of `now`.
        """
        # TODO 9. Which bucket? Then ask it.
        raise NotImplementedError("Budget.begin")

    def finish(self, user, now, most, written):
        """The answer is complete: `written` tokens came out of at most `most`. Give back the rest."""
        # TODO 10.
        raise NotImplementedError("Budget.finish")


def call(send, now, tries=5, patience=30, spread=1, chance=random.random):
    """A polite client. Returns (the time of success, or None if it gave up; how often it sent).

    send(time) returns (ok, wait), like ask. After a refusal wait as long as you were told, plus a random extra of
    chance() * spread seconds, so that not all clients come back together. chance() gives a number from 0 to 1.
    Send at most `tries` times, and never later than now + patience.
    """
    # TODO 11. Do not sleep: just move the time forward.
    raise NotImplementedError("call")
