"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: softmax
# ### See it: what does temperature do?
#
# The same ten scores for "The capital of France is", at three temperatures. A low one all but removes the
# alternatives. A high one gives them a real chance. The order never changes.
import matplotlib.pyplot as plt

words = ["Paris", "a", "the", "located", "one", "in", "known", "home", "not", "Lyon"]
scores = [6.2, 3.9, 3.6, 3.1, 2.6, 2.4, 2.0, 1.7, 1.2, 0.9]

figure, axes = plt.subplots(1, 3, sharey=True)
for axis, temperature in zip(axes, [0.5, 1, 2]):
    chances = softmax(scores, temperature)
    axis.barh(words, chances, height=0.7)
    axis.text(chances[0] + 0.03, 0, f"{chances[0]:.0%}", va="center")
    axis.set_title(f"temperature {temperature}")
    axis.set_xlabel("probability")
    axis.set_xlim(0, 1.25)
    axis.set_xticks([0, 0.5, 1])
    axis.grid(False, axis="y")
axes[0].invert_yaxis()
plt.show()

# %% after: top_p
# ### See it: which cut follows the model?
#
# How many of the ten tokens stay in the draw. Top-k keeps 4 whatever happens. Top-p keeps few when the model is sure
# (low temperature) and more when it is not. Change `limit` and run it again.
limit = 0.9
temperatures = np.arange(0.2, 2.51, 0.05)

by_count = [np.count_nonzero(top_k(softmax(scores, t), 4)) for t in temperatures]
by_share = [np.count_nonzero(top_p(softmax(scores, t), limit)) for t in temperatures]

plt.step(temperatures, by_share, where="mid", label=f"top-p {limit}")
plt.step(temperatures, by_count, where="mid", label="top-k 4")
plt.ylim(0, 10.5)
plt.title("Tokens left to draw from")
plt.xlabel("temperature")
plt.ylabel("tokens")
plt.legend()
plt.show()

# %% after: sample
# ### See it: do the draws follow the probabilities?
#
# Your `sample`, called `draws` times. The bars are what came out, the dots what the probabilities promise. With 100
# draws they miss each other visibly. Try 10,000.
draws = 100

chances = softmax(scores, 1.5)
random = np.random.default_rng(0)
drawn = np.bincount([sample(chances, random.random()) for _ in range(draws)], minlength=len(words))

plt.bar(words, drawn / draws, width=0.7, label=f"{draws:,} draws")
plt.plot(words, chances, "o", color="C1", markersize=8, label="probability")
plt.grid(False, axis="x")
plt.title("What was drawn at temperature 1.5")
plt.ylabel("share")
plt.legend()
plt.show()
