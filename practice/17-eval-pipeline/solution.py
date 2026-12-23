"""An eval pipeline: check the judge, compare two versions, decide, release to a few, watch, and learn from failures.

Reference answer. A result is True for a good answer and False for a bad one.
"""

import hashlib
import math
from collections import deque


def judge_agreement(judge, people):
    """Compare a model judge with people on the same answers. Returns (accuracy, kappa).

    accuracy = share of answers where they agree
    kappa    = (accuracy - chance) / (1 - chance), where chance is how often they would agree
               if each kept its own share of True but handed them out at random
    Return kappa 0.0 when chance is 1.
    """
    n = len(people)
    accuracy = sum(j == p for j, p in zip(judge, people)) / n
    judge_true, people_true = sum(judge) / n, sum(people) / n
    chance = judge_true * people_true + (1 - judge_true) * (1 - people_true)
    return accuracy, (accuracy - chance) / (1 - chance) if chance < 1 else 0.0


def corrected_rate(measured, catches_good, catches_bad):
    """Estimate the true share of good answers from the share that a judge called good.

    The judge calls a good answer good with chance catches_good, and a bad one bad with chance catches_bad, so
    measured = true x catches_good + (1 - true) x (1 - catches_bad). Solve for true and keep it within 0 and 1.
    """
    true = (measured - (1 - catches_bad)) / (catches_good + catches_bad - 1)
    return min(1.0, max(0.0, true))


def paired_z(old, new):
    """Compare two versions on the same tasks. Both are dicts from task name to result.

    Only tasks where they differ carry information. With `won` tasks that only the new version got right
    and `lost` tasks that only the old one did: z = (won - lost) / sqrt(won + lost), or 0.0 if there are none.
    """
    won = sum(new[t] and not old[t] for t in old)
    lost = sum(old[t] and not new[t] for t in old)
    return (won - lost) / math.sqrt(won + lost) if won + lost else 0.0


def gate(old, new, must_pass, lowest_z):
    """Decide on a release. Returns (ship, reason).

    1. A failed must-pass task blocks it, whatever the score: "must-pass: a, b" (names sorted).
    2. Then a z-score below lowest_z blocks it: "worse".
    3. Otherwise ship: "ok".
    """
    failed = sorted(t for t in must_pass if not new[t])
    if failed:
        return False, "must-pass: " + ", ".join(failed)
    if paired_z(old, new) < lowest_z:
        return False, "worse"
    return True, "ok"


def in_canary(user, release, share):
    """Is this user among the first to get this release?

    Take the SHA-256 of "release:user", read its first 8 hex digits as a number, and divide by 2^32.
    The user is in if that is below share. The same user always gets the same answer for one release.
    """
    digest = hashlib.sha256(f"{release}:{user}".encode()).hexdigest()
    return int(digest[:8], 16) / 2**32 < share


class Monitor:
    """Watches graded answers from production and says when to roll back."""

    def __init__(self, expected, window, limit):
        """expected: share of good answers before the release. limit: standard errors below it that mean trouble."""
        self.expected, self.limit = expected, limit
        self.recent = deque(maxlen=window)

    def add(self, good):
        """Record one result. Returns True when it is time to roll back.

        Wait until the window is full. Then compare the share of good answers in it with `expected`:
        the standard error is sqrt(expected x (1 - expected) / window).
        """
        self.recent.append(good)
        n = self.recent.maxlen
        if len(self.recent) < n:
            return False
        error = math.sqrt(self.expected * (1 - self.expected) / n)
        return sum(self.recent) / n < self.expected - self.limit * error


def add_failures(tasks, failures, limit):
    """Turn production failures into test tasks. Returns a new list: the old tasks, then at most `limit` new ones.

    failures lists the questions that went wrong, with repeats. Add the most frequent first (ties: first seen).
    Questions that differ only in capitals or spacing are the same one; skip those already in tasks.
    """

    def key(question):
        return " ".join(question.lower().split())

    known = {key(t) for t in tasks}
    counts, first = {}, {}
    for question in failures:
        k = key(question)
        if k not in known:
            counts[k] = counts.get(k, 0) + 1
            first.setdefault(k, question)
    ranked = sorted(counts, key=lambda k: -counts[k])
    return list(tasks) + [first[k] for k in ranked[:limit]]
