"""Planning and reflection: find the best order, walk it, think again when surprised, check, and remember.

Fill in every TODO, then run pytest.
A map is a dict from a place to the set of places next to it. Roads go both ways. A road is written as a pair (a, b)
with a < b. The agent has a map, but some roads on it are closed, and it only notices when it stands in front of one.
"""

from collections import deque
from itertools import permutations


def road(a, b):
    """The name of the road between two places. Given."""
    return (a, b) if a < b else (b, a)


def distances(streets, start, shut=()):
    """Steps from start to every place that can be reached without the roads in `shut`. Returns a dict."""
    # TODO 1. Breadth-first search: a deque of places, and a dict with the steps to each place seen so far.
    raise NotImplementedError("distances")


def best_order(streets, start, home, stops, needs, shut=()):
    """The plan: visit all stops and go home with as few steps as possible. Returns (steps, order as a list).

    needs maps a stop to the stop that must come before it. A stop that is not in needs can be visited at any time, and
    if the needed one is not in `stops`, it has been visited already. Return any of the best orders.
    There is a way between any two places.
    """
    # TODO 2. Trying all permutations is fine for a few stops. Work out the distances between stops only once.
    raise NotImplementedError("best_order")


def run(streets, home, stops, needs, closed, known=()):
    """Do all errands and come home. Plan at the start, and again only when a road turns out to be closed.

    closed: the roads that are really closed. The agent may only use them to see whether the road in front of it is
    open. known: closed roads that it knows about from the start.
    Returns a dict: "walked" (steps), "plans" (how many plans it made), "visited" (stops in the order they were done)
    and "learned" (the set of closed roads it ran into today).
    A closed road costs no step, since it can be seen from the crossing. A surprise with no stops left, on the way
    home, needs no new plan: just take another way.
    """
    # TODO 3. Two loops: while there are stops left, or it is not at home: walk towards the next goal of the plan.
    #         From `at`, a good next place is one step closer to the goal, by the map and without the shut roads.
    # TODO 4. If the road to it is closed: learn it, and make a new plan from here for the stops that are left.
    raise NotImplementedError("run")


def attempt(work, check, tries):
    """Let a model work until a check from outside is happy. Returns (result, True or False: did it pass, tries used).

    work(problems) returns a result. problems is the list of all problems so far, oldest first, so that the model
    does not repeat them. check(result) returns None if it is fine, or a text that says what is wrong.
    If the last try does not pass either, return that result with False. Do not hide the failure.
    """
    # TODO 5. Hand over a copy of the list, so that nobody can change yours.
    raise NotImplementedError("attempt")


def reflect(notes, learned, passed, today, keep):
    """Update the notes at the end of a day. notes maps a closed road to the day on which it was last seen closed.

    learned: roads that were found closed today. passed: roads that were used today, so they are open.
    Forget what was last seen more than `keep` days ago: the road may be open again. Returns a new dict.
    """
    # TODO 6.
    raise NotImplementedError("reflect")


def chance_without_mistake(steps, right, caught=0.0):
    """The chance that a task ends without a mistake.

    Each step is right with chance `right`. A mistake is caught with chance `caught`, and then it is repaired.
    """
    # TODO 7.
    raise NotImplementedError("chance_without_mistake")
