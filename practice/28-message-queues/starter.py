"""A small message queue: hide, confirm, try again, set aside. And a card firm that charges only once.

Fill in every TODO, then run pytest. Time is a plain number of seconds that you pass in, so nothing here has to wait.
"""

import math  # noqa: F401 (you will need it)


class WorkFailed(Exception):
    """The work did not succeed this time."""


class Queue:
    """Hands out messages. A taken message is hidden, and comes back unless someone confirms it in time."""

    def __init__(self, hide=30, max_tries=5):
        self.hide, self.max_tries = hide, max_tries
        self.messages = []  # dicts with id, body, tries, ready_at, receipt. Oldest first.
        self.aside = []  # the dead-letter queue: messages that were tried too often
        self.count = 0

    def _find(self, receipt):
        """The message that was handed out with this receipt, or None. Only the newest receipt counts."""
        return next((m for m in self.messages if m["receipt"] == receipt), None)

    def send(self, body, now):
        """Store a message. It is ready at once. Returns its id."""
        self.count += 1
        self.messages.append({"id": self.count, "body": body, "tries": 0, "ready_at": now, "receipt": None})
        return self.count

    def take(self, now):
        """Hand out the oldest ready message as (receipt, body, tries), or None if there is none.

        A message is ready when ready_at <= now. Taking it adds one to its tries, hides it for self.hide seconds
        and gives it a new receipt: the pair (id, tries).
        A ready message that already had max_tries tries is moved to self.aside instead.
        """
        # TODO 1. Go through list(self.messages), a copy, because you may remove some. Skip hidden ones.
        # TODO 2. Tried too often? Move it to self.aside and look at the next one.
        # TODO 3. Otherwise update tries, ready_at and receipt, and return the three values.
        raise NotImplementedError("take")

    def confirm(self, receipt):
        """The work is done: remove the message. True if it was removed.

        An old receipt does nothing: someone else has the message by now.
        """
        # TODO 4. self._find does the search.
        raise NotImplementedError("confirm")

    def extend(self, receipt, now):
        """The worker is alive and needs more time: hide the message for self.hide seconds from now."""
        # TODO 5. True if the receipt was still good.
        raise NotImplementedError("extend")

    def give_back(self, receipt, now, wait=0):
        """The work failed: make the message ready again after `wait` seconds."""
        # TODO 6. True if the receipt was still good.
        raise NotImplementedError("give_back")


def pause(tries, rng, first=1, most=60):
    """Seconds to wait after this many failed tries: first, 2·first, 4·first … but never above `most`.

    Then multiply by a random factor between 0.5 and 1.5 (rng.uniform), so that not everyone returns at once.
    """
    # TODO 7. The first try that fails gives tries = 1.
    raise NotImplementedError("pause")


class CardFirm:
    """Charges cards. The same key is charged only once, however often it is sent."""

    def __init__(self):
        self.charges = []  # every charge that really happened, as (key, amount)
        self.answers = {}  # key -> the answer that was given
        self.up = True

    def charge(self, key, amount):
        """Charge the card and return a payment number, or raise WorkFailed while the firm is down.

        A known key gets its first answer again, without a new charge.
        """
        # TODO 8. Check self.up first, then look for the key.
        raise NotImplementedError("charge")


def work(queue, handle, now, rng):
    """One worker, one message. Returns "nothing", "done" or "failed".

    handle(body) does the work and raises WorkFailed if it did not succeed.
    Confirm only after the work, so that a crash loses nothing. After a failure, give the message back with a pause.
    """
    # TODO 9. Take, handle, confirm. In that order.
    # TODO 10. Catch WorkFailed only. Any other error is a crash: let it through, and the message comes back by itself.
    raise NotImplementedError("work")


def drain_seconds(per_second, burst_per_second, burst_seconds, workers, work_seconds):
    """How long it takes to clear the line after a burst.

    Capacity is workers / work_seconds. During the burst the rest piles up. Afterwards only the capacity
    that normal orders leave over works on the pile. 0 if nothing piles up, math.inf if nothing is left over.
    """
    # TODO 11. How much piles up, and how fast does it shrink?
    raise NotImplementedError("drain_seconds")
