"""A load balancer in parts: picking a server, health checks, retries with a budget, and a sizing sum.

Reference answer. Servers are numbered from 0. `allowed` lists the ones that may be used.
"""

import math


class ServerError(Exception):
    """A server refused the request or did not answer in time."""


def pick_least(loads, allowed):
    """The allowed server with the fewest requests. Ties go to the lowest number."""
    return min(allowed, key=lambda i: (loads[i], i))


def pick_two(loads, allowed, rng):
    """Draw two different allowed servers with rng.sample, and return the one with fewer requests.

    With only one allowed server, return it.
    """
    if len(allowed) == 1:
        return allowed[0]
    return pick_least(loads, rng.sample(allowed, 2))


class HealthChecker:
    """Decides which servers get traffic, from the results of regular probes. All servers start healthy."""

    def __init__(self, servers, needed=2):
        self.needed = needed  # probes in a row before a server changes state
        self.healthy = [True] * servers
        self.streak = [0] * servers  # probes in a row that disagree with `healthy`

    def report(self, server, ok):
        """One probe finished. A probe that agrees with the current state ends the streak."""
        self.streak[server] = 0 if ok == self.healthy[server] else self.streak[server] + 1
        if self.streak[server] >= self.needed:
            self.healthy[server] = ok
            self.streak[server] = 0

    def allowed(self):
        """The numbers of the healthy servers, or of all servers if none is healthy."""
        up = [i for i, healthy in enumerate(self.healthy) if healthy]
        return up or list(range(len(self.healthy)))


class RetryBudget:
    """Allows retries as a share of normal requests, plus a small reserve. The reserve starts full."""

    def __init__(self, share=0.1, reserve=10):
        self.share, self.reserve = share, reserve
        self.level = float(reserve)

    def earn(self):
        """A new request arrived. It earns `share` of a retry, but the level never passes `reserve`."""
        self.level = min(self.reserve, self.level + self.share)

    def spend(self):
        """True if a retry may go out now. That costs 1. A refused retry costs nothing."""
        if self.level < 1:
            return False
        self.level -= 1
        return True


def call(send, pick, allowed, retries, budget):
    """Send one request, and retry on another server if it fails. Returns the answer.

    send(server) returns an answer or raises ServerError. pick(options) chooses one server from a list.
    There are at most `retries` retries, and each must be paid for with budget.spend().
    Never pick a server that has already failed, unless all of them have.
    When no retry is left or allowed, raise the last ServerError.
    """
    budget.earn()
    tried = []
    while True:
        server = pick([i for i in allowed if i not in tried] or allowed)
        tried.append(server)
        try:
            return send(server)
        except ServerError:
            if len(tried) > retries or not budget.spend():
                raise


def servers_needed(per_second, seconds, slots, target, spare):
    """Servers for a steady load.

    Each request takes `seconds` of work, and a server works on `slots` requests at once.
    Servers should be busy for at most `target` of the time (0.75 means 75%). Round up, then add `spare`.
    """
    working = per_second * seconds
    return math.ceil(round(working / slots / target, 9)) + spare
