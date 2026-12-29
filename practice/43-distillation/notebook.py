"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: soften
# ### See it: what does the teacher know besides the answer?
#
# A teacher looks at a photo of a cat. At temperature 1 it seems to know just one thing. A higher temperature brings
# out the rest: a lynx is nearly right, a dog less so, and a car is nonsense. A plain label says none of that. Too
# high, and all differences fade.
import matplotlib.pyplot as plt

choices = ["cat", "lynx", "dog", "rabbit", "car", "spoon"]
logits = np.array([9.0, 6.0, 4.0, 2.5, -2.0, -3.0])

figure, axes = plt.subplots(1, 3, sharey=True)
for axis, temperature in zip(axes, [1, 3, 20]):
    bars = axis.barh(choices, 100 * soften(logits, temperature), height=0.7)
    axis.bar_label(bars, fmt="%.0f%%", padding=3)
    axis.set(title=f"temperature {temperature}", xlim=(0, 125), xticks=[])
    axis.grid(False)
axes[0].invert_yaxis()
plt.show()

# %% after: train_student
# ### See it: what is a teacher worth?
#
# 300 examples, of which only a few have a label, and a third of those labels are random. The student that learns from
# labels alone needs many of them. The one that also gets the teacher's chances is good from the start, because the
# teacher has something to say about every example. Average of 4 worlds.
def world(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    teacher = x @ np.array([[3.0, -3.0, 0.0], [1.0, 1.0, -4.0]])
    noisy = np.where(rng.random(n) < 1 / 3, rng.integers(0, 3, n), teacher.argmax(axis=1))
    return x, teacher, noisy


def right(labelled, truth):
    results = []
    for seed in range(4):
        x, teacher, labels = world(300, seed)
        labels[labelled:] = -1
        weights, bias = train_student(x, teacher, labels, 2.0, truth)
        fresh, best, _ = world(2000, 100 + seed)
        results.append(np.mean((fresh @ weights + bias).argmax(axis=1) == best.argmax(axis=1)))
    return 100 * np.mean(results)


amounts = [3, 10, 30, 100, 300]
plt.plot(amounts, [right(n, 0.1) for n in amounts], marker="o", label="teacher and labels")
plt.plot(amounts, [right(n, 1.0) for n in amounts], marker="o", label="labels only")
plt.xscale("log")
plt.xticks(amounts, amounts)
plt.minorticks_off()
plt.title("Answers like the teacher's, on new examples")
plt.xlabel("examples with a label")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: best_match
# ### See it: do a bit of everything, or one thing well?
#
# The teacher, the bars, gives two kinds of answers. The student can only make a single hill. "cover" punishes it for
# every answer of the teacher that it misses, so it spreads out, and often lands in the middle, where the teacher
# never is. "pick" punishes it for answers that the teacher would not give, so it chooses one kind and does that well.
place = np.arange(30)


def hill(centre, width):
    shape = np.exp(-((place - centre) ** 2) / (2 * width**2)) + 1e-9
    return shape / shape.sum()


two_kinds = 0.6 * hill(8, 2) + 0.4 * hill(21, 2)
students = np.array([hill(centre, width) for centre in range(30) for width in (1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10)])

plt.bar(place, two_kinds, color="gray", alpha=0.4, width=0.8, label="teacher")
for direction in ["cover", "pick"]:
    plt.plot(place, students[best_match(two_kinds, students, direction)], label=f'student, "{direction}"')
plt.xticks([])
plt.grid(False, axis="x")
plt.xlabel("possible answers")
plt.ylabel("chance")
plt.legend()
plt.show()
