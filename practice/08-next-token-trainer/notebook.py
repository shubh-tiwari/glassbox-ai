"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: train
# ### See it: what did the model learn?
#
# On the left the model after 2 steps, on the right after 200. Each row is a token, and shows how likely the model
# thinks every next token is. "sat" is always followed by "on", so that square fills up. After "the" four words
# are possible, and the model learns to split its bet.
import matplotlib.pyplot as plt

text = "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat ."
words = build_vocab(text)
pairs = pair_counts(text, words)

figure, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.7))
for axis, steps in zip(axes, [2, 200]):
    table, _ = train(pairs, 20, steps)
    image = axis.imshow(softmax(table), cmap="Blues_r", vmin=0, vmax=1)
    axis.set_title(f"after {steps} steps")
    axis.set_xticks(range(len(words)), words, rotation=60)
    axis.set_xlabel("next token")
    axis.grid(False)
axes[0].set_yticks(range(len(words)), words)
axes[0].set_ylabel("current token")
figure.colorbar(image, ax=axes, label="probability")
plt.show()

# %% after: train
# ### See it: when should training stop?
#
# The same training, tested after each step on text the model never saw. Both losses fall at first. Then the model
# starts to learn the training text by heart, and gets worse at everything else.
unseen = pair_counts("the dog sat on the mat . the mat saw the cat . the cat saw the rug .", words)
table, seen_losses, unseen_losses = np.zeros_like(pairs), [], []

for _ in range(61):
    seen_losses.append(loss(table, pairs))
    unseen_losses.append(loss(table, unseen))
    table = table - 20 * gradient(table, pairs)

best = int(np.argmin(unseen_losses))
plt.plot(seen_losses, label="training text")
plt.plot(unseen_losses, label="unseen text")
plt.plot(best, unseen_losses[best], "o", color="C1", markersize=8)
plt.annotate(f"best after {best} steps", (best, unseen_losses[best]), xytext=(6, 12), textcoords="offset points")
plt.ylim(0, 2.3)
plt.title("Loss at learning rate 20")
plt.xlabel("step")
plt.ylabel("loss")
plt.legend()
plt.show()

# %% after: loss_floor
# ### See it: how fast, and how low?
#
# Three learning rates head for the same floor, the dashed line from your `loss_floor`. A small rate needs far more steps
# to get there. No rate gets below it. Change `rates` and run it again: what happens at 200?
rates = [1, 5, 20]

for rate in rates:
    _, losses = train(pairs, rate, 100)
    plt.plot(losses, label=f"learning rate {rate}")

floor = loss_floor(pairs)
plt.axhline(floor, color="gray", linestyle="--")
plt.text(100, floor - 0.04, f"floor {floor:.3f}", ha="right", va="top")
plt.ylim(bottom=0)
plt.title("Training loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.legend()
plt.show()
