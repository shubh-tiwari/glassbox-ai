"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: finetune
# ### See it: what does it cost to hold on?
#
# An old task that needs three of six weights, and a new one with few examples. Each point is a training run with a
# stronger or weaker pull to the old weights. Down and to the left is best: both tasks work. If the pull holds the
# important weights only, the others are free to learn. If it holds all alike, one task has to pay for the other.
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
truth = np.array([1.0, -2.0, 0.5, 1.5, -1.0, 2.0])
old_x = rng.normal(size=(200, 6)) * [1, 1, 1, 0.05, 0.05, 0.05]
new_x = rng.normal(size=(4, 6))
old_task, new_task = (old_x, old_x @ truth), (new_x, new_x @ truth)
begin = np.concatenate([np.linalg.lstsq(old_x[:, :3], old_task[1], rcond=None)[0], np.zeros(3)])


def mistakes(w, task):
    return float(((task[0] @ w - task[1]) ** 2).mean())


by_use = importance(old_x)
for label, held in [("holds what matters", by_use), ("holds all alike", np.full(6, by_use.mean()))]:
    ends = [finetune(begin, new_task, matters=held, strength=s) for s in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]]
    plt.loglog([mistakes(w, old_task) for w in ends], [mistakes(w, new_task) for w in ends], marker="o", label=label)
plt.title("Error on both tasks, with a weak to a strong pull")
plt.xlabel("error on the old task")
plt.ylabel("error on the new task")
plt.legend()
plt.show()

# %% after: mix
# ### See it: can you meet in the middle?
#
# Here nothing was protected, and the training forgot a good part of the old task. Your `mix` walks from the old
# weights, on the left, to the trained ones. No further training is needed. Somewhere on the way both errors are
# moderate, and you can choose the place afterwards.
trained = finetune(begin, new_task)
parts = np.linspace(0, 1, 21)
for label, task in [("old task", old_task), ("new task", new_task)]:
    plt.plot(parts, [mistakes(mix(begin, trained, s), task) for s in parts], label=label)
plt.ylim(bottom=0)
plt.title("Error between the old and the trained weights")
plt.xlabel("share of the way")
plt.ylabel("error")
plt.legend(loc="upper center")
plt.show()

# %% after: keep_sample
# ### See it: is the sample fair?
#
# 1,000 examples pass by and only 50 may stay. The bars count, over 400 streams, from which part of the stream the
# kept ones come. With your `keep_sample` every part has the same share, the dashed line, though nobody knew how long
# the stream would be. If you simply keep the last 50, all of the past is gone.
rng = np.random.default_rng(0)
kept = np.concatenate([keep_sample(range(1000), 50, rng) for _ in range(400)])
counts = np.histogram(kept, bins=20, range=(0, 1000))[0] / 400
plt.bar(np.arange(20) * 50 + 25, counts, width=40)
plt.axhline(2.5, color="gray", linestyle="--", linewidth=1)
plt.ylim(0, 4)
plt.grid(False, axis="x")
plt.title("Kept examples from each part of the stream")
plt.xlabel("place in the stream")
plt.ylabel("examples, on average")
plt.show()
