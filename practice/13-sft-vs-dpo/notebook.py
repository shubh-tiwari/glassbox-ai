"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: sft_step
# ### See it: what does copying teach?
#
# In the examples, 70% of the answers are correct with steps, 20% are correct but curt and 10% are padded. The lines
# are the chances of the model, the dashes are the examples. Your steps bring them together: the good answer, and the
# padding as well. SFT cannot know that one of its examples is worse than the others.
import matplotlib.pyplot as plt

names = ["Correct, with steps", "Correct but curt", "Vague", "Long and padded", "Confident and wrong", "Refuses"]
begin = np.log([0.1, 0.22, 0.3, 0.18, 0.15, 0.05])
shown = np.array([0.7, 0.2, 0.0, 0.1, 0.0, 0.0])

copied, history = begin, [softmax(begin)]
for _ in range(200):
    copied, _ = sft_step(copied, shown, 0.3)
    history.append(softmax(copied))

for color, i in enumerate([0, 3, 4]):
    plt.plot([100 * p[i] for p in history], color=f"C{color}", label=names[i])
    plt.axhline(100 * shown[i], color=f"C{color}", linestyle="--", linewidth=1)
plt.ylim(-2, 80)
plt.title("Chance of three of the answers (dashed: share in the examples)")
plt.xlabel("step")
plt.ylabel("%")
plt.legend(loc="center right")
plt.show()

# %% after: dpo_step
# ### See it: what do comparisons teach?
#
# The same model, tuned in both ways. DPO only saw pairs: "with steps" beats "padded", "with steps" beats "wrong", and
# "curt" beats "vague". Now padding nearly disappears, because someone said that it is worse. But no pair compared
# "with steps" to "curt", so the model does not learn which of the two is better.
pairs = [(0, 3), (0, 4), (1, 2)]
tuned = begin
for _ in range(400):
    tuned, _ = dpo_step(tuned, begin, pairs, 0.9, 0.5, 1.0)

spots = np.arange(len(names))
for shift, label, scores, color in [(-0.27, "before", begin, "gray"), (0, "SFT", copied, "C0"), (0.27, "DPO", tuned, "C1")]:
    plt.barh(spots + shift, 100 * softmax(scores), height=0.24, color=color, label=label)
plt.yticks(spots, names)
plt.gca().invert_yaxis()
plt.grid(False, axis="y")
plt.title("Chance of each answer")
plt.xlabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: kl
# ### See it: what does beta hold back?
#
# DPO, trained to the end with different values of beta. With a small beta the model runs far away from where it
# began. With a large one it hardly dares to move. The best answer gains less and less, and that is the trade: a real
# model that moves far also loses other abilities.
betas = [0.1, 0.2, 0.3, 0.5, 1, 2, 5]
moves, good = [], []
for beta in betas:
    scores = begin
    for _ in range(600):
        scores, _ = dpo_step(scores, begin, pairs, 0.9, beta, 2 / beta**2)
    moves.append(kl(softmax(scores), softmax(begin)))
    good.append(100 * softmax(scores)[0])

figure, axes = plt.subplots(1, 2)
axes[0].plot(betas, moves, marker="o")
axes[0].set(title="Distance from the start (KL)", ylabel="nats", ylim=(0, None))
axes[1].plot(betas, good, marker="o", color="C1")
axes[1].set(title='Chance of "correct, with steps"', ylabel="%", ylim=(0, 105))
for axis in axes:
    axis.set_xscale("log")
    axis.set_xticks([0.1, 0.3, 1, 5], [0.1, 0.3, 1, 5])
    axis.minorticks_off()
    axis.set_xlabel("beta")
plt.show()
