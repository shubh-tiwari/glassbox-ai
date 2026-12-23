"""How much can you trust an eval score? Reference answer."""

import math


def seeded_random(seed):
    """A small seeded generator (mulberry32), the same one the site uses. Returns a function giving numbers in [0, 1)."""
    state = seed & 0xFFFFFFFF

    def random():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return random


def wilson(passes, n, z=1.96):
    """Wilson score interval for a pass rate. Returns (low, high).

    Unlike p ± z·SE, it stays inside [0, 1] and behaves at 0%, 100% and small n.
    """
    p = passes / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def pass_all(p, k):
    """Chance that a task which passes with probability p passes on all k independent attempts."""
    return p**k


def tasks_needed(p_a, p_b, z_alpha=1.96, z_beta=0.84):
    """Tasks per model to detect the gap between two pass rates (5% significance, 80% power)."""
    if p_a == p_b:
        return math.inf
    return math.ceil((z_alpha + z_beta) ** 2 * (p_a * (1 - p_a) + p_b * (1 - p_b)) / (p_a - p_b) ** 2)


def simulate_eval(p, n, seed):
    """One simulated eval: n independent tasks, each passing with probability p. Returns a list of booleans."""
    random = seeded_random(seed)
    return [random() < p for _ in range(n)]


def score_gaps(p_better, p_worse, n, runs, seed):
    """Run two models through `runs` evals of n tasks. Returns, per run, passes(better) − passes(worse).

    Draw order matters for matching the site: for each task, one number for the better model, then one for the worse.
    """
    random = seeded_random(seed)
    gaps = []
    for _ in range(runs):
        better = worse = 0
        for _ in range(n):
            better += random() < p_better
            worse += random() < p_worse
        gaps.append(better - worse)
    return gaps


def wrong_winner_rate(p_better, p_worse, n, runs, seed):
    """Share of runs in which the worse model scores at least as high as the better one."""
    gaps = score_gaps(p_better, p_worse, n, runs, seed)
    return sum(gap <= 0 for gap in gaps) / runs
