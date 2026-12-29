"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: schedule
# ### See it: how do you cut a job?
#
# Four chapters, each with three parts: find, check, write. On top, every worker has a whole chapter, and nobody waits
# for anybody. Below, one worker finds, one checks and one writes, and the fourth has nothing to do. Each part has to
# be handed on, and the gaps are waiting time.
import matplotlib.pyplot as plt

needs = [[] if p % 3 == 0 else [p - 1] for p in range(12)]
seconds = [30, 20, 40] * 4
cuts = {"one chapter each": [p // 3 for p in range(12)], "one kind of work each": [p % 3 for p in range(12)]}

figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 4.4))
for axis, (title, owner) in zip(axes, cuts.items()):
    starts = schedule(seconds, needs, owner, handoff=10)
    for p, start in enumerate(starts):
        axis.barh(owner[p], seconds[p] - 1, left=start, height=0.7, color=f"C{p % 3}", label=["find", "check", "write"][p] if p < 3 else None)
    end = max(s + t for s, t in zip(starts, seconds))
    axis.set(title=f"{title}: {end} s", yticks=range(4), yticklabels=[f"worker {w + 1}" for w in range(4)])
    axis.set_ylim(3.6, -0.6)
    axis.grid(False, axis="y")
axes[0].legend(loc="center right")
axes[1].set_xlabel("seconds")
plt.show()

# %% after: team_tokens
# ### See it: what does a team cost?
#
# A job with 24 parts. The work itself costs the same for one agent or many. But every worker has to read its setup
# and a brief, and to report back. With a small job, that is most of the bill. The larger the job, the less it
# matters.
crews = [0, 1, 2, 4, 8, 16, 24]
for parts in [6, 24, 96]:
    plt.plot(crews, [team_tokens(n, parts) / team_tokens(0, parts) for n in crews], marker="o", label=f"{parts} parts")
plt.axhline(1, color="gray", linestyle="--", linewidth=1)
plt.ylim(bottom=0)
plt.title("Tokens, compared with one agent alone")
plt.xlabel("workers (0: one agent alone)")
plt.ylabel("times as many")
plt.legend(loc="upper left")
plt.show()

# %% after: best_team
# ### See it: how many workers are too many?
#
# 36 minutes of work that can be shared out freely, and 15 seconds in which the lead looks after each worker. The
# first workers bring a lot. Then the lead becomes the bottleneck, and every new worker makes it slower. The dots are
# what your `best_team` finds. With more care per worker, the best team is smaller.
crews = range(1, 41)
for color, each in enumerate([5, 15, 45]):
    plt.plot(crews, [(each * n + 2160 / n) / 60 for n in crews], color=f"C{color}", label=f"{each} s per worker")
    best = best_team(2160, each, 40)
    plt.plot(best, (each * best + 2160 / best) / 60, "o", color=f"C{color}", markersize=8)
plt.ylim(0, 38)
plt.title("Time for the whole job")
plt.xlabel("workers")
plt.ylabel("minutes")
plt.legend()
plt.show()
