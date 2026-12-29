"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: judge_agreement
# ### See it: which judge is any good?
#
# Two judges and more and more good answers. One judge says "good" to everything. The other one really reads, and is
# right in 90% of the cases. On the left, their agreement with people looks the same when 90% of the answers are good.
# On the right, kappa tells them apart: the judge that always says yes stays at zero.
import matplotlib.pyplot as plt

shares = list(range(50, 100, 5))


def careful(good, bad):
    return [True] * round(0.9 * good) + [False] * (good - round(0.9 * good)) + [False] * round(0.9 * bad) + [True] * (bad - round(0.9 * bad))


figure, axes = plt.subplots(1, 2)
for label, judge in [("really reads", careful), ("always says good", lambda good, bad: [True] * (good + bad))]:
    scores = [judge_agreement(judge(10 * s, 1000 - 10 * s), [True] * (10 * s) + [False] * (1000 - 10 * s)) for s in shares]
    axes[0].plot(shares, [100 * accuracy for accuracy, _ in scores], marker="o", label=label)
    axes[1].plot(shares, [kappa for _, kappa in scores], marker="o", label=label)
axes[0].set(title="Agreement with people", xlabel="good answers, in %", ylabel="%", ylim=(0, 105))
axes[1].set(title="Kappa", xlabel="good answers, in %", ylim=(-0.05, 1.05))
axes[0].legend(loc="lower right")
plt.show()

# %% after: gate
# ### See it: what does the gate let through?
#
# The old version is right in 80% of the tasks. New versions change one task in five, for better or worse. Each point
# is 300 simulated releases through your `gate`, with a lowest z of -1. With 100 tasks, many bad versions still get
# through. With 1,000 tasks the gate sees clearly. A version that is just as good is stopped now and then in both
# cases.
import random


def shipped(change, n, runs=300):
    rng, passed = random.Random(0), 0
    for _ in range(runs):
        old = {t: rng.random() < 0.8 for t in range(n)}
        new = {t: rng.random() < 0.8 + 5 * change if rng.random() < 0.2 else result for t, result in old.items()}
        passed += gate(old, new, [], -1)[0]
    return 100 * passed / runs


changes = [-0.06, -0.04, -0.02, 0, 0.02, 0.04]
for n in [100, 1000]:
    plt.plot([100 * c for c in changes], [shipped(c, n, 300 if n == 100 else 100) for c in changes], marker="o", label=f"{n} tasks")
plt.axvline(0, color="gray", linestyle="--", linewidth=1)
plt.ylim(0, 105)
plt.title("Versions that are released")
plt.xlabel("real change of the pass rate, in points")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: Monitor
# ### See it: how fast does the alarm ring?
#
# 90% of the answers are good, until a release breaks something at answer 300 and only 75% are. Your monitor looks at
# the last 50 or the last 200 answers. The short window jumps around, but it can react quickly. The long one is calm
# and slow. The crosses mark the first alarm of each.
rng = random.Random(4)
answers = [rng.random() < (0.9 if i < 300 else 0.75) for i in range(600)]

for color, window in enumerate([50, 200]):
    monitor, line, first = Monitor(0.9, window, 3), [], None
    for i, good in enumerate(answers):
        alarm = monitor.add(good)
        line.append(100 * sum(monitor.recent) / window if len(monitor.recent) == window else None)
        if alarm and first is None:
            first = i
    plt.plot([i for i, v in enumerate(line) if v is not None], [v for v in line if v is not None], color=f"C{color}", label=f"last {window} answers")
    if first is not None:
        plt.plot(first, line[first], "X", color=f"C{color}", markersize=11)
plt.axvline(300, color="gray", linestyle="--", linewidth=1)
plt.ylim(50, 102)
plt.title("Good answers in the window (dashed: the bad release)")
plt.xlabel("answer")
plt.ylabel("%")
plt.legend(loc="lower left")
plt.show()
