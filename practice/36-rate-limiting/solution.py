"""Rate limiting: three ways to count, a budget of work, many threads, and a polite client.

Reference answer. Nothing here sleeps or looks at a clock: the time is always an argument, so every test runs at once.
"""

import math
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
        number = now // self.window
        count = self.count if number == self.number else 0
        if need > self.limit:
            return False, math.inf
        if count + need > self.limit:
            return False, (number + 1) * self.window - now
        self.number, self.count = number, count + need
        return True, 0


class SlidingWindow:
    """At most `limit` in any stretch of `window` seconds. Remembers every request it let in."""

    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.log = []  # (time, need), oldest first

    def ask(self, now, need=1):
        """Same as above. A request from exactly `window` seconds ago no longer counts.

        The wait: until enough of the oldest ones have dropped out.
        """
        self.log = [(t, n) for t, n in self.log if t > now - self.window]
        room = self.limit - sum(n for _, n in self.log)
        if need <= room:
            self.log.append((now, need))
            return True, 0
        for t, n in self.log:
            room += n
            if need <= room:
                return False, t + self.window - now
        return False, math.inf


def sliding_estimate(before, now, along):
    """A sliding window from two counts: the last full window and the current one.

    along: how much of the current window has passed, from 0 to 1. Assume the last window was filled evenly.
    """
    return before * (1 - along) + now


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
        with self.lock:
            now = max(now, self.at)
            tokens = min(self.size, self.tokens + (now - self.at) * self.rate)
            if need > self.size:
                return False, math.inf
            if tokens < need - 1e-9:
                return False, (need - tokens) / self.rate
            self.tokens, self.at = tokens - need, now
            return True, 0

    def give_back(self, now, amount):
        """Return tokens that were not used. The bucket never holds more than `size`."""
        with self.lock:
            now = max(now, self.at)
            self.tokens = min(self.size, self.tokens + (now - self.at) * self.rate + amount)
            self.at = now


class Budget:
    """Limits the tokens of a language model, with one bucket for each user."""

    def __init__(self, rate, size):
        self.rate, self.size = rate, size
        self.buckets = {}

    def begin(self, user, now, prompt, most):
        """A call starts: `prompt` tokens go in and at most `most` come out. Reserve both. Returns what ask returns.

        A user who was never seen before gets a full bucket of their own, as of `now`.
        """
        if user not in self.buckets:
            self.buckets[user] = TokenBucket(self.rate, self.size)
            self.buckets[user].at = now
        return self.buckets[user].ask(now, prompt + most)

    def finish(self, user, now, most, written):
        """The answer is complete: `written` tokens came out of at most `most`. Give back the rest."""
        self.buckets[user].give_back(now, most - written)


def call(send, now, tries=5, patience=30, spread=1, chance=random.random):
    """A polite client. Returns (the time of success, or None if it gave up; how often it sent).

    send(time) returns (ok, wait), like ask. After a refusal wait as long as you were told, plus a random extra of
    chance() * spread seconds, so that not all clients come back together. chance() gives a number from 0 to 1.
    Send at most `tries` times, and never later than now + patience.
    """
    end = now + patience
    for sent in range(1, tries + 1):
        ok, wait = send(now)
        if ok:
            return now, sent
        now += wait + chance() * spread
        if now > end:
            break
    return None, sent
