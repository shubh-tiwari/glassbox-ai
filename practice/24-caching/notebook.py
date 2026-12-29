"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: FadingCache
# ### See it: which cache survives the night?
#
# Readers ask for 1,000 items, a few of them very often. Between the dashed lines a job reads thousands of other items
# once each, for example a backup. Your LRU cache throws out its favourites for items nobody asks for again. Your
# fading cache counts uses, and keeps them.
import random

import matplotlib.pyplot as plt

ITEMS = 1000
odds = [1 / rank for rank in range(1, ITEMS + 1)]


def hits_over_time(cache, reads=24_000, window=800):
    rng, rates, hits = random.Random(0), [], 0
    asked = rng.choices(range(ITEMS), odds, k=reads)
    for now, key in enumerate(asked):
        if cache.get(key, now) is None:
            cache.set(key, "copy", now)
        else:
            hits += 1
        if 8000 <= now < 14_000 and cache.get(("backup", now), now) is None:
            cache.set(("backup", now), "copy", now)
        if now % 4000 == 0 and isinstance(cache, FadingCache):
            cache.fade()
        if (now + 1) % window == 0:
            rates.append(100 * hits / window)
            hits = 0
    return [window * (i + 1) for i in range(len(rates))], rates


for label, cache in [("least recently used", Cache(100)), ("least used, fading", FadingCache(100))]:
    plt.plot(*hits_over_time(cache), label=label)

for edge in (8000, 14_000):
    plt.axvline(edge, color="gray", linestyle="--")
plt.ylim(0, 100)
plt.title("Readers who find their item in the cache")
plt.xlabel("reads")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: popular_share
# ### See it: how large should the cache be?
#
# The line is your formula: what a cache would catch if it always held exactly the most popular items. The dots are your
# two caches, which have to find out for themselves. The first few items do most of the work. After that, every further
# step needs a much larger cache.
sizes = [10, 20, 50, 100, 200, 400, 800]


def hit_rate(cache, reads=20_000):
    rng, hits = random.Random(1), 0
    for now, key in enumerate(rng.choices(range(ITEMS), odds, k=reads)):
        if cache.get(key, now) is None:
            cache.set(key, "copy", now)
        elif now >= reads / 2:  # the first half fills the cache
            hits += 1
    return 100 * hits / (reads / 2)


plt.plot(sizes, [100 * popular_share(size, ITEMS) for size in sizes], label="the most popular items (formula)")
plt.plot(sizes, [hit_rate(FadingCache(size)) for size in sizes], "o", label="least used, fading")
plt.plot(sizes, [hit_rate(Cache(size)) for size in sizes], "o", label="least recently used")
plt.xscale("log")
plt.xticks(sizes, sizes)
plt.minorticks_off()
plt.ylim(0, 100)
plt.title("Reads answered by the cache")
plt.xlabel("room in the cache, for 1,000 items")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: hit_rate_needed
# ### See it: why does the last percent matter?
#
# A database that can answer 5,000 reads per second, behind a cache. The line shows how much traffic the two can take
# together. From 90% to 95% the traffic doubles, and from 95% to 97.5% again. The other way round, a cache that drops
# from 95% to 90% sends twice as much to the database. The dots are your `hit_rate_needed`.
database = 5000
loads = [5000, 10_000, 20_000, 50_000, 100_000, 200_000]
needed = [100 * hit_rate_needed(load, database) for load in loads]
curve = [i / 10 for i in range(0, 976)]

plt.plot(curve, [database / (1 - rate / 100) for rate in curve])
plt.plot(needed, loads, "o", color="C1")
for rate, load in zip(needed, loads):
    if load >= 20_000:
        plt.annotate(f"{load:,} need {rate:g}%", (rate, load), xytext=(-9, 0), textcoords="offset points", ha="right", va="center")
plt.title("Reads per second that cache and database can take")
plt.xlabel("% of reads answered by the cache")
plt.ylabel("reads per second")
plt.show()
