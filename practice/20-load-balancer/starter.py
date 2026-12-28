"""A load balancer in parts: picking a server, health checks, retries with a budget, and a sizing sum.

Fill in every TODO, then run pytest. Servers are numbered from 0. `allowed` lists the ones that may be used.
"""

import math  # noqa: F401 (you will need it)


class ServerError(Exception):
    """A server refused the request or did not answer in time."""


def pick_least(loads, allowed):
    """The allowed server with the fewest requests. Ties go to the lowest number."""
    # TODO 1. Compare only the servers in `allowed`.
    raise NotImplementedError("pick_least")


def pick_two(loads, allowed, rng):
    """Draw two different allowed servers with rng.sample, and return the one with fewer requests.

    With only one allowed server, return it.
    """
    # TODO 2. rng is a random.Random. rng.sample(allowed, 2) gives two different servers.
    raise NotImplementedError("pick_two")


class HealthChecker:
    """Decides which servers get traffic, from the results of regular probes. All servers start healthy."""

    def __init__(self, servers, needed=2):
        self.needed = needed  # probes in a row before a server changes state
        self.healthy = [True] * servers
        self.streak = [0] * servers  # probes in a row that disagree with `healthy`

    def report(self, server, ok):
        """One probe finished. A probe that agrees with the current state ends the streak."""
        # TODO 3. Update the streak. When it reaches self.needed, flip the state and start again from 0.
        raise NotImplementedError("report")

    def allowed(self):
        """The numbers of the healthy servers, or of all servers if none is healthy."""
        # TODO 4. If everything looks dead, sending somewhere beats sending nowhere.
        raise NotImplementedError("allowed")


class RetryBudget:
    """Allows retries as a share of normal requests, plus a small reserve. The reserve starts full."""

    def __init__(self, share=0.1, reserve=10):
        self.share, self.reserve = share, reserve
        self.level = float(reserve)

    def earn(self):
        """A new request arrived. It earns `share` of a retry, but the level never passes `reserve`."""
        # TODO 5.
        raise NotImplementedError("earn")

    def spend(self):
        """True if a retry may go out now. That costs 1. A refused retry costs nothing."""
        # TODO 6.
        raise NotImplementedError("spend")


def call(send, pick, allowed, retries, budget):
    """Send one request, and retry on another server if it fails. Returns the answer.

    send(server) returns an answer or raises ServerError. pick(options) chooses one server from a list.
    There are at most `retries` retries, and each must be paid for with budget.spend().
    Never pick a server that has already failed, unless all of them have.
    When no retry is left or allowed, raise the last ServerError.
    """
    # TODO 7. The request earns first: budget.earn().
    # TODO 8. Pick among the servers not tried yet (or all, if none is left) and send.
    # TODO 9. On ServerError: stop if the retries are used up or the budget says no. Otherwise go again.
    raise NotImplementedError("call")


def servers_needed(per_second, seconds, slots, target, spare):
    """Servers for a steady load.

    Each request takes `seconds` of work, and a server works on `slots` requests at once.
    Servers should be busy for at most `target` of the time (0.75 means 75%). Round up, then add `spare`.
    """
    # TODO 10. How many requests are being worked on at any moment? How many servers is that?
    # TODO 11. Divide by target and round up. Use round(x, 9) first, so that 8.000000001 does not become 9.
    raise NotImplementedError("servers_needed")
