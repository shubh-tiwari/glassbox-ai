"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: make_example
# ### See it: what is the model shown?
#
# 3,000 training examples from your `make_example`. At time 0 they are clean data, at −1.5 and +1.5. At time 1 they are
# pure noise. The colour is what the model has to predict: blue points have to move up on their way to noise, red ones
# down. In the middle both colours lie on top of each other, so no model can always be right.
import matplotlib.pyplot as plt
import numpy as np

groups, spread = [(-1.5, 0.7), (1.5, 0.3)], 0.25
random = seeded_random(3)
shown = np.array([make_example(random, groups, spread) for _ in range(3000)])

plt.scatter(shown[:, 1], shown[:, 0], c=shown[:, 2], s=6, cmap="RdBu", vmin=-4, vmax=4)
plt.colorbar(label="noise − data")
plt.ylim(-3.5, 3.5)
plt.xlabel("time")
plt.ylabel("position")
plt.show()

# %% after: train
# ### See it: the whole model
#
# After training, every cell of your table holds the average direction of the examples that fell into it. White cells
# at the edges have seen few examples or none. To generate, a point starts on the right and goes left. On the way blue
# cells push it down and red ones up, until it reaches one of the two groups.
table = train(40_000, 0.1, groups, spread, 1)

plt.imshow(np.array(table).T, origin="lower", extent=(0, 1, X_MIN, X_MAX), aspect="auto", cmap="RdBu", vmin=-4, vmax=4, interpolation="nearest")
plt.colorbar(label="predicted noise − data")
plt.grid(False)
plt.xlabel("time")
plt.ylabel("position")
plt.show()

# %% after: mean_loss
# ### See it: why does the loss stop falling?
#
# The loss on fresh examples after more and more training. It drops quickly and then stays near 1.9. That is not a
# failure: the rest cannot be predicted, because different data and noise end up at the same point.
amounts = [0, 250, 500, 1000, 2000, 4000, 8000, 16_000, 32_000]
measured = [mean_loss(train(n, 0.1, groups, spread, 1), groups, spread, 2000, 99) for n in amounts]

plt.plot(amounts, measured, marker="o")
plt.ylim(0, 3.5)
plt.title("Loss on fresh examples")
plt.xlabel("training examples")
plt.ylabel("loss")
plt.show()

# %% after: sample
# ### See it: from noise to data
#
# 1,000 points from your `sample`, before and after training. The line is the real data. An untrained model returns the
# noise it started from. The trained one finds both groups, and roughly how large each is.
# About one point in eleven gets stuck between them: those cells saw almost no examples and still predict 0.
places = np.linspace(-3.5, 3.5, 300)
real = sum(share * np.exp(-((places - centre) ** 2) / (2 * spread**2)) / (spread * math.sqrt(2 * math.pi)) for centre, share in groups)

figure, axes = plt.subplots(1, 2, sharey=True)
for axis, amount in zip(axes, [0, 40_000]):
    made = sample(train(amount, 0.1, groups, spread, 1), 1000, 20, 7)
    axis.hist(made, bins=np.arange(-3.5, 3.6, 0.2), density=True, label="generated")
    axis.plot(places, real, label="real data")
    axis.set(title=f"after {amount:,} examples" if amount else "untrained", xlabel="position")
axes[0].set_ylabel("how often")
axes[0].legend()
plt.show()
