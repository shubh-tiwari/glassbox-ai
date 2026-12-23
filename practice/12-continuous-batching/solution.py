"""Schedule many requests on one model: static and continuous batching. Reference answer.

A request is a dict: arrival (ms), prompt (tokens to read) and output (tokens to write).
The model works in steps. One step can read prompt tokens for some requests and write one token for others.
"""

STEP_MS = 20.0  # every step costs this, however full the batch is
READ_MS = 0.1  # plus this per prompt token read
WRITE_MS = 0.5  # plus this per request that is writing (or holding its place)


def admit(lanes, waiting, now, policy):
    """Move arrived requests from the front of `waiting` into empty lanes, lowest lane first. Changes both lists.

    lanes is a list with one entry per slot: a request, or None if it is empty.
    static: only when every lane is empty. continuous: whenever any lane is empty.
    """
    if policy == "static" and any(r is not None for r in lanes):
        return
    for i, lane in enumerate(lanes):
        if lane is None and waiting and waiting[0]["arrival"] <= now:
            lanes[i] = waiting.pop(0)


def share_reading(remaining, chunk):
    """Split one step's reading budget over requests, first come first served.

    remaining lists the prompt tokens each still has to read. chunk is the most one step may read in total,
    or None for no limit. Returns the tokens each one reads in this step.
    """
    budget = float("inf") if chunk is None else chunk
    takes = []
    for tokens in remaining:
        take = min(tokens, budget)
        budget -= take
        takes.append(take)
    return takes


def step_time(read_tokens, writers):
    """Milliseconds for one step."""
    return STEP_MS + READ_MS * read_tokens + WRITE_MS * writers


def simulate(requests, slots, policy, chunk=None):
    """Run every request to the end. Returns, for each request in order, the times (ms) its tokens appeared."""
    waiting = sorted(({**r, "id": i, "read": 0, "times": []} for i, r in enumerate(requests)), key=lambda r: r["arrival"])
    order = list(waiting)
    lanes = [None] * slots
    now = 0.0
    while waiting or any(r is not None for r in lanes):
        admit(lanes, waiting, now, policy)
        active = sorted((r for r in lanes if r is not None), key=lambda r: (r["arrival"], r["id"]))
        if not active:
            now = float(waiting[0]["arrival"])  # nothing to do until the next request arrives
            continue
        readers = [r for r in active if r["read"] < r["prompt"]]
        writers = [r for r in active if r["read"] == r["prompt"]]  # static: finished ones still hold a place
        takes = share_reading([r["prompt"] - r["read"] for r in readers], chunk)
        now += step_time(sum(takes), len(writers))
        for r, take in zip(readers, takes):
            r["read"] += take
        for r in active:
            # reading the last of the prompt also yields the first token
            if r["read"] == r["prompt"] and len(r["times"]) < r["output"]:
                r["times"].append(now)
        done = [r is None or len(r["times"]) == r["output"] for r in lanes]
        if policy == "continuous":
            lanes = [None if finished else r for r, finished in zip(lanes, done)]
        elif all(done):
            lanes = [None] * slots
    return [r["times"] for r in sorted(order, key=lambda r: r["id"])]


def summarize(requests, times):
    """The numbers a serving team watches.

    tokens_per_second: output tokens over the time from 0 to the last token
    mean_first_token:  average wait from arrival to first token, in ms
    longest_pause:     longest gap between two tokens of the same request, in ms
    """
    first = [t[0] - r["arrival"] for r, t in zip(requests, times)]
    gaps = [b - a for t in times for a, b in zip(t, t[1:])]
    return {
        "tokens_per_second": sum(len(t) for t in times) / max(t[-1] for t in times) * 1000,
        "mean_first_token": sum(first) / len(first),
        "longest_pause": max(gaps, default=0.0),
    }
