"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: found_at_k
# ### See it: how long must the shortlist be?
#
# Simulated requests: the right tool usually gets a higher score than the others, but not always. With 20 tools, a
# shortlist of a few is enough. With 1,000 tools there are always some that score well by chance, so the same
# shortlist misses the right one more often.
import random

import matplotlib.pyplot as plt


def simulated_cases(tools, requests=150):
    rng, made = random.Random(0), []
    for _ in range(requests):
        scores = {f"tool_{i}": max(0.0, rng.gauss(0.3, 0.12)) for i in range(tools)}
        right = f"tool_{rng.randrange(tools)}"
        scores[right] = max(0.0, rng.gauss(0.7, 0.12))
        made.append((scores, right))
    return made


lengths = [1, 2, 3, 5, 10, 20]
for tools in [20, 200, 1000]:
    cases = simulated_cases(tools)
    plt.plot(lengths, [100 * found_at_k(cases, k) for k in lengths], marker="o", label=f"{tools} tools")
plt.xscale("log")
plt.xticks(lengths, lengths)
plt.minorticks_off()
plt.ylim(0, 105)
plt.title("Requests whose right tool is in the shortlist")
plt.xlabel("length of the shortlist")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: chance_of_run
# ### See it: is a longer shortlist always better?
#
# The same requests with 200 tools, and now the model chooses from the shortlist with your `chances`. It reads the
# descriptions better than the search does, but only sees what is on the list. If the list is too short, the right
# tool is missing. If it is long, there is more to confuse. Over a run of 8 steps, every step has to be right, so the
# difference grows.
cases = simulated_cases(200)
single = []
for k in lengths:
    rng, hits = random.Random(1), []
    for scores, right in cases:
        loaded = {name: rng.gauss(0.8 if name == right else 0.45, 0.1) for name in shortlist(scores, k)}
        hits.append(chances(loaded, 0.05, 0.4).get(right, 0.0))
    single.append(sum(hits) / len(hits))

plt.plot(lengths, [100 * p for p in single], marker="o", label="one step")
plt.plot(lengths, [100 * chance_of_run([p] * 8) for p in single], marker="o", label="8 steps in a row")
plt.xscale("log")
plt.xticks(lengths, lengths)
plt.minorticks_off()
plt.ylim(0, 105)
plt.title("Chance that the right tool is used")
plt.xlabel("length of the shortlist")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: cost_at_end
# ### See it: where should new tools go?
#
# A run in which every third step needs another set of five tools. If the definitions stand in front, each change
# makes the whole conversation behind them new, and nothing comes from the cache. Added at the end, the old part stays
# cached. Loading all 60 tools from the start is simple, but you carry them through the whole run.
sizes = {f"tool_{i}": 300 for i in range(60)}


def sets(steps):
    return [[f"tool_{(5 * (step // 3) + i) % 60}" for i in range(5)] for step in range(steps)]


runs = [3, 6, 9, 12, 18, 24, 30]
for label, price in [
    ("changing set in front", lambda n: cost_in_front(sets(n), sizes, 2000, 1500)),
    ("added at the end", lambda n: cost_at_end(sets(n), sizes, 2000, 1500)),
    ("all 60 from the start", lambda n: cost_in_front([list(sizes)] * n, sizes, 2000, 1500)),
]:
    plt.plot(runs, [price(n) / 1000 for n in runs], marker="o", label=label)
plt.ylim(bottom=0)
plt.title("Cost of a run")
plt.xlabel("steps")
plt.ylabel("thousand full-price tokens")
plt.legend()
plt.show()
