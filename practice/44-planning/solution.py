"""Planning and reflection: find the best order, walk it, think again when surprised, check, and remember.

Reference answer.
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
    steps = {start: 0}
    queue = deque([start])
    while queue:
        at = queue.popleft()
        for to in streets[at]:
            if to not in steps and road(at, to) not in shut:
                steps[to] = steps[at] + 1
                queue.append(to)
    return steps


def best_order(streets, start, home, stops, needs, shut=()):
    """The plan: visit all stops and go home with as few steps as possible. Returns (steps, order as a list).

    needs maps a stop to the stop that must come before it. A stop that is not in needs can be visited at any time, and
    if the needed one is not in `stops`, it has been visited already. Return any of the best orders.
    There is a way between any two places.
    """
    far = {place: distances(streets, place, shut) for place in {start, *stops}}
    best = None
    for order in permutations(stops):
        if any(needs.get(stop) in order[i + 1 :] for i, stop in enumerate(order)):
            continue
        route = [start, *order, home]
        steps = sum(far[a][b] for a, b in zip(route, route[1:]))
        if best is None or steps < best[0]:
            best = (steps, list(order))
    return best


def run(streets, home, stops, needs, closed, known=()):
    """Do all errands and come home. Plan at the start, and again only when a road turns out to be closed.

    closed: the roads that are really closed. The agent may only use them to see whether the road in front of it is
    open. known: closed roads that it knows about from the start.
    Returns a dict: "walked" (steps), "plans" (how many plans it made), "visited" (stops in the order they were done)
    and "learned" (the set of closed roads it ran into today).
    A closed road costs no step, since it can be seen from the crossing. A surprise with no stops left, on the way
    home, needs no new plan: just take another way.
    """
    at, left, shut, learned = home, list(stops), set(known), set()
    walked, plans, visited, plan = 0, 0, [], None
    while left or at != home:
        if left and plan is None:
            plan = best_order(streets, at, home, left, needs, shut)[1]
            plans += 1
        goal = plan[0] if left else home
        if at != goal:
            far = distances(streets, goal, shut)
            ahead = next(p for p in sorted(streets[at]) if road(at, p) not in shut and far.get(p) == far[at] - 1)
            if road(at, ahead) in closed:
                shut.add(road(at, ahead))
                learned.add(road(at, ahead))
                plan = None
                continue
            at = ahead
            walked += 1
        if left and at == goal:
            visited.append(plan.pop(0))
            left.remove(at)
    return {"walked": walked, "plans": plans, "visited": visited, "learned": learned}


def attempt(work, check, tries):
    """Let a model work until a check from outside is happy. Returns (result, True or False: did it pass, tries used).

    work(problems) returns a result. problems is the list of all problems so far, oldest first, so that the model
    does not repeat them. check(result) returns None if it is fine, or a text that says what is wrong.
    If the last try does not pass either, return that result with False. Do not hide the failure.
    """
    problems = []
    for n in range(1, tries + 1):
        result = work(list(problems))
        problem = check(result)
        if problem is None:
            return result, True, n
        problems.append(problem)
    return result, False, tries


def reflect(notes, learned, passed, today, keep):
    """Update the notes at the end of a day. notes maps a closed road to the day on which it was last seen closed.

    learned: roads that were found closed today. passed: roads that were used today, so they are open.
    Forget what was last seen more than `keep` days ago: the road may be open again. Returns a new dict.
    """
    new = {**notes, **{r: today for r in learned}}
    return {r: day for r, day in new.items() if r not in passed and today - day <= keep}


def chance_without_mistake(steps, right, caught=0.0):
    """The chance that a task ends without a mistake.

    Each step is right with chance `right`. A mistake is caught with chance `caught`, and then it is repaired.
    """
    return (1 - (1 - right) * (1 - caught)) ** steps
