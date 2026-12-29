"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: can_teach
# ### See it: which questions teach something?
#
# A group in which all answers are right, or all are wrong, teaches nothing: every answer is as good as the average.
# So questions that are far too easy or far too hard are wasted. A larger group finds a rare right answer more often,
# and learns from harder questions.
import matplotlib.pyplot as plt

levels = np.linspace(0, 1, 101)
for size in [2, 8, 32]:
    plt.plot(100 * levels, 100 * can_teach(levels, size), label=f"group of {size}")
plt.ylim(0, 105)
plt.title("Chance that a group teaches something")
plt.xlabel("chance that one answer is right, in %")
plt.ylabel("%")
plt.legend(loc="lower center")
plt.show()

# %% after: update
# ### See it: a habit is born
#
# A tiny model adds numbers. For each digit it can write out the step, which costs tokens, or do it in its head. In
# the head, steps with a carry often go wrong and easy ones hardly ever. Nobody tells the model any of this. It only
# sees which answers are right, and what they cost. Your `update` makes it write out the hard steps and skip the easy
# ones.
def practise(everybody_pays, carries, steps=150):
    rng = np.random.default_rng(3)
    logits, lines = np.array([-2.2, -2.2]), []
    for _ in range(steps):
        chance = 1 / (1 + np.exp(-logits))
        lines.append(100 * chance)
        could = np.broadcast_to(np.array([2.0, carries]), (8, 8, 2))
        did = rng.binomial(could.astype(int), chance).astype(float)
        head = could - did
        right = rng.random((8, 8)) < 0.97 ** head[..., 0] * 0.35 ** head[..., 1] * 0.99 ** did.sum(axis=2)
        tokens = 2 + 16 * did.sum(axis=2) + 2 * head.sum(axis=2)
        points = right - 0.2 * tokens / 100 * (True if everybody_pays else right)
        logits = update(logits, did, could, advantages(points), 0.3)
    return np.array(lines)


habits = practise(everybody_pays=False, carries=2)
plt.plot(habits[:, 1], label="steps with a carry")
plt.plot(habits[:, 0], label="easy steps")
plt.ylim(0, 105)
plt.title("How often the model writes a step out")
plt.xlabel("training step")
plt.ylabel("%")
plt.legend(loc="center right")
plt.show()

# %% after: update
# ### See it: a small change that ruins it
#
# Harder sums now, with seven carries, so that at first nearly all answers are wrong. The only difference between the
# lines is who pays for tokens. If wrong answers pay as well, the cheapest wrong answer is the best of its group. So
# the model learns to write less and never finds out that writing would help. That is why your `reward` gives a wrong
# answer a plain 0.
for label, everybody_pays in [("only right answers pay", False), ("wrong answers pay too", True)]:
    plt.plot(practise(everybody_pays, carries=7, steps=700)[:, 1], label=label)
plt.ylim(0, 105)
plt.title("How often the model writes a carry out")
plt.xlabel("training step")
plt.ylabel("%")
plt.legend(loc="center right")
plt.show()
