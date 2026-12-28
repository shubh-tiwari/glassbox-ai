"""Multi-agent teams: share out a job, work out who waits, run workers side by side, and check what comes back.

Fill in every TODO, then run pytest.
A job has parts 0, 1, 2, ... needs is a list: needs[p] holds the parts that must be finished before part p can start.
A part only ever needs parts with a smaller number.
"""

from concurrent.futures import ThreadPoolExecutor  # noqa: F401, for TODO 6


def longest_chain(seconds, needs):
    """The least time any team needs, however large: the longest chain of parts that wait for each other."""
    # TODO 1. When could each part end, if nobody was ever busy with something else?
    raise NotImplementedError("longest_chain")


def share_out(units, workers):
    """Cut a list of units (such as chapters) into runs of neighbours, one run per worker. Returns a list of lists.

    Worker w (0, 1, ...) gets the units from ceil(w * n / workers) up to, but not including, ceil((w + 1) * n / workers),
    where n is the number of units. So the sizes differ by at most one. Use whole numbers only: -(-a // b) rounds up.
    """
    # TODO 2.
    raise NotImplementedError("share_out")


def schedule(seconds, needs, owner, handoff):
    """When does each part start, if every worker does its parts in the order of their numbers? Returns a list.

    owner[p] is the worker who does part p. A worker does one part at a time. A part can start once everything it needs
    is there: at once if the same worker did it, and `handoff` seconds after its end if it was somebody else.
    """
    # TODO 3. One loop over the parts is enough, since a part only needs smaller numbers.
    raise NotImplementedError("schedule")


def team_tokens(workers, parts, setup=12_000, plan=2_000, brief=800, part=6_000, summary=300, final=3_000):
    """All tokens that are read or written once, by a lead with workers, or by one agent alone if workers is 0.

    Every agent reads its setup. Every part costs `part`, and the final text `final`. Only a team has a plan, a brief for
    each worker and a summary for each part. The last two count twice: one agent writes them and another reads them.
    """
    # TODO 4.
    raise NotImplementedError("team_tokens")


def best_team(work, per_worker, most):
    """Which number of workers from 1 to most is fastest, if the time is per_worker * n + work / n? The smallest, if equal."""
    # TODO 5.
    raise NotImplementedError("best_team")


def run_team(briefs, work, at_once):
    """Run work(brief) for every brief in threads, at most `at_once` at the same time. Returns a list in the order of briefs.

    Each entry is ("ok", result), or ("failed", the text of the error) if that worker raised an exception. One failed
    worker must not stop the others.
    """
    # TODO 6. ThreadPoolExecutor(max_workers=...) and its map, which keeps the order.
    raise NotImplementedError("run_team")


def review(parts, reports):
    """What the lead finds when it puts the reports together. parts: the names of all parts. reports: one dict per
    worker, from the name of a part to its answer. Returns a dict of three sorted lists:

    "missing": nobody did it. "doubled": two or more workers did it and all agree. "conflict": they do not agree.
    Work on something that is not in parts is ignored.
    """
    # TODO 7.
    raise NotImplementedError("review")
