"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: wilson
# ### See it: how sure is a score of 70%?
#
# The band shows all true pass rates that fit a score of 70%. With 10 tasks, anything from 40% to 89% is possible. The
# band gets narrow only slowly: to halve it, you need four times as many tasks.
import matplotlib.pyplot as plt

sizes = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
bands = [wilson(0.7 * n, n) for n in sizes]

plt.fill_between(sizes, [100 * low for low, _ in bands], [100 * high for _, high in bands], alpha=0.3, label="true rates that fit")
plt.axhline(70, color="C0", label="the score")
plt.xscale("log")
plt.xticks(sizes, sizes)
plt.minorticks_off()
plt.ylim(0, 100)
plt.title("What a score of 70% tells you")
plt.xlabel("tasks in the eval")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: pass_all
# ### See it: what if it has to work every time?
#
# A pass rate says how often one attempt works. Users come back every day. An agent that is right 90% of the time gets
# through ten days without a mistake in about one case of three. Every further nine helps a lot.
attempts = range(1, 21)
for p in [0.99, 0.95, 0.9]:
    plt.plot(attempts, [100 * pass_all(p, k) for k in attempts], marker="o", label=f"right {100 * p:.0f}% of the time")
plt.ylim(0, 105)
plt.xticks([1, 5, 10, 15, 20])
plt.title("Chance that all attempts work")
plt.xlabel("attempts in a row")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: wrong_winner_rate
# ### See it: how often does the worse model win?
#
# One model passes 75% of all tasks, the other 70%. Each bar counts simulated evals by the gap that you would see.
# With 50 tasks, a good part of them lies at zero or below: there the worse model ties or wins. With 500 tasks, that
# hardly happens any more.
figure, axes = plt.subplots(1, 2, sharey=True, sharex=True)
for axis, n in zip(axes, [50, 500]):
    gaps = [100 * gap / n for gap in score_gaps(0.75, 0.70, n, 300, seed=1)]
    axis.hist([[g for g in gaps if g > 0], [g for g in gaps if g <= 0]], bins=[-21 + 4 * i for i in range(14)], stacked=True, label=["better model ahead", "tie, or worse model ahead"])
    axis.set(title=f"{n} tasks", xlabel="gap in the scores, in points")
    axis.grid(False, axis="x")
axes[0].set_ylabel("evals out of 300")
axes[0].legend(loc="upper left", fontsize=8)
plt.show()
