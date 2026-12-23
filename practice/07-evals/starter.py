"""How much can you trust an eval score? Fill in every TODO, then run pytest."""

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
    # TODO 1. p = passes / n
    # TODO 2. centre = (p + z²/2n) ÷ (1 + z²/n)
    # TODO 3. half = z · √(p(1 − p)/n + z²/4n²) ÷ (1 + z²/n)
    # TODO 4. Return (centre − half, centre + half), clipped to [0, 1].
    raise NotImplementedError("wilson")


def pass_all(p, k):
    """Chance that a task which passes with probability p passes on all k independent attempts."""
    # TODO 5. Independent attempts multiply.
    raise NotImplementedError("pass_all")


def tasks_needed(p_a, p_b, z_alpha=1.96, z_beta=0.84):
    """Tasks per model to detect the gap between two pass rates (5% significance, 80% power)."""
    # TODO 6. Equal rates can never be told apart: return math.inf.
    # TODO 7. (z_alpha + z_beta)² × (p_a(1 − p_a) + p_b(1 − p_b)) ÷ (p_a − p_b)², rounded up.
    raise NotImplementedError("tasks_needed")


def simulate_eval(p, n, seed):
    """One simulated eval: n independent tasks, each passing with probability p. Returns a list of booleans."""
    # TODO 8. Make a generator with seeded_random(seed). A task passes when random() < p.
    raise NotImplementedError("simulate_eval")


def score_gaps(p_better, p_worse, n, runs, seed):
    """Run two models through `runs` evals of n tasks. Returns, per run, passes(better) − passes(worse).

    Draw order matters for matching the site: for each task, one number for the better model, then one for the worse.
    """
    # TODO 9. One generator for everything. For each run, for each task: draw for the better model, then for the worse.
    # TODO 10. Append passes(better) − passes(worse) for each run.
    raise NotImplementedError("score_gaps")


def wrong_winner_rate(p_better, p_worse, n, runs, seed):
    """Share of runs in which the worse model scores at least as high as the better one."""
    # TODO 11. The share of gaps that are 0 or negative.
    raise NotImplementedError("wrong_winner_rate")
