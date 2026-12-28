"""Multi-agent teams: share out a job, work out who waits, run workers side by side, and check what comes back.

Reference answer.
A job has parts 0, 1, 2, ... needs is a list: needs[p] holds the parts that must be finished before part p can start.
A part only ever needs parts with a smaller number.
"""

from concurrent.futures import ThreadPoolExecutor


def longest_chain(seconds, needs):
    """The least time any team needs, however large: the longest chain of parts that wait for each other."""
    end = []
    for p, takes in enumerate(seconds):
        end.append(takes + max((end[q] for q in needs[p]), default=0))
    return max(end)


def share_out(units, workers):
    """Cut a list of units (such as chapters) into runs of neighbours, one run per worker. Returns a list of lists.

    Worker w (0, 1, ...) gets the units from ceil(w * n / workers) up to, but not including, ceil((w + 1) * n / workers),
    where n is the number of units. So the sizes differ by at most one. Use whole numbers only: -(-a // b) rounds up.
    """
    n = len(units)
    return [units[-(-w * n // workers) : -(-(w + 1) * n // workers)] for w in range(workers)]


def schedule(seconds, needs, owner, handoff):
    """When does each part start, if every worker does its parts in the order of their numbers? Returns a list.

    owner[p] is the worker who does part p. A worker does one part at a time. A part can start once everything it needs
    is there: at once if the same worker did it, and `handoff` seconds after its end if it was somebody else.
    """
    starts, free = [], {}
    for p, me in enumerate(owner):
        there = [starts[q] + seconds[q] + (handoff if owner[q] != me else 0) for q in needs[p]]
        starts.append(max([free.get(me, 0), *there]))
        free[me] = starts[p] + seconds[p]
    return starts


def team_tokens(workers, parts, setup=12_000, plan=2_000, brief=800, part=6_000, summary=300, final=3_000):
    """All tokens that are read or written once, by a lead with workers, or by one agent alone if workers is 0.

    Every agent reads its setup. Every part costs `part`, and the final text `final`. Only a team has a plan, a brief for
    each worker and a summary for each part. The last two count twice: one agent writes them and another reads them.
    """
    alone = setup + parts * part + final
    if workers == 0:
        return alone
    return alone + workers * setup + plan + 2 * workers * brief + 2 * parts * summary


def best_team(work, per_worker, most):
    """Which number of workers from 1 to most is fastest, if the time is per_worker * n + work / n? The smallest, if equal."""
    return min(range(1, most + 1), key=lambda n: per_worker * n + work / n)


def run_team(briefs, work, at_once):
    """Run work(brief) for every brief in threads, at most `at_once` at the same time. Returns a list in the order of briefs.

    Each entry is ("ok", result), or ("failed", the text of the error) if that worker raised an exception. One failed
    worker must not stop the others.
    """
    def one(brief):
        try:
            return "ok", work(brief)
        except Exception as error:
            return "failed", str(error)

    with ThreadPoolExecutor(max_workers=at_once) as pool:
        return list(pool.map(one, briefs))


def review(parts, reports):
    """What the lead finds when it puts the reports together. parts: the names of all parts. reports: one dict per
    worker, from the name of a part to its answer. Returns a dict of three sorted lists:

    "missing": nobody did it. "doubled": two or more workers did it and all agree. "conflict": they do not agree.
    Work on something that is not in parts is ignored.
    """
    found = {"missing": [], "doubled": [], "conflict": []}
    for name in sorted(parts):
        answers = [report[name] for report in reports if name in report]
        if not answers:
            found["missing"].append(name)
        elif any(answer != answers[0] for answer in answers):
            found["conflict"].append(name)
        elif len(answers) > 1:
            found["doubled"].append(name)
    return found
