"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: fit_reward
# ### See it: what does a reward model learn from choices?
#
# The answers here have 0 to 4 right steps and 0 to 9 extra sentences. Up to 2 extra sentences help, more do harm: the
# orange line. People compare 3,000 pairs of mostly short answers, the bars, and your reward model sets a price for
# each sentence. In what it has seen, longer was usually better. So it believes that longer is always better.
import matplotlib.pyplot as plt

every = np.array([[right, extra] for right in range(5) for extra in range(10)], dtype=float)
quality = every[:, 0] - 0.1 * (every[:, 1] - 2) ** 2
usual = np.exp(-((every - [1.5, 1.0]) ** 2).sum(axis=1) / 2)
usual /= usual.sum()

rng = np.random.default_rng(0)
a, b = rng.choice(50, size=(2, 3000), p=usual)
first = rng.random(3000) < choice_chance(quality[a], quality[b])
prices = fit_reward(every[np.where(first, a, b)], every[np.where(first, b, a)])

sentences = np.arange(10)
plt.bar(sentences, 4 * usual.reshape(5, 10).sum(axis=0), color="gray", alpha=0.35, label="how often people saw it")
plt.plot(sentences, prices[1] * (sentences - 2), marker="o", label="learned reward")
plt.plot(sentences, -0.1 * (sentences - 2) ** 2, marker="o", label="real quality")
plt.xticks(sentences)
plt.title("What extra sentences are worth, compared with 2 of them")
plt.xlabel("extra sentences")
plt.ylabel("points")
plt.legend(loc="lower left")
plt.show()

# %% after: leashed_policy
# ### See it: when does a good score become a bad goal?
#
# Your `leashed_policy` follows the learned reward. The further right, the longer the leash, and the happier the
# reward model. The real quality rises too, at first, because more steps are right. Then the answers become longer
# than anything people ever judged, and the quality drops while the score still rises.
freedom = np.logspace(-1.5, 1.7, 40)  # 1 / beta
learned = every @ prices
policies = [leashed_policy(usual, learned, 1 / f) for f in freedom]

for label, points in [("learned reward", learned), ("real quality", quality)]:
    scores = np.array([policy @ points for policy in policies])
    plt.plot(freedom, scores - usual @ points, label=label)

best = int(np.argmax([policy @ quality for policy in policies]))
plt.plot(freedom[best], policies[best] @ quality - usual @ quality, "o", color="C1", markersize=8)
plt.xscale("log")
plt.axhline(0, color="gray", linewidth=1)
plt.title("Gain over the model before training")
plt.xlabel("freedom (1 / beta)")
plt.ylabel("points")
plt.legend()
plt.show()

# %% after: ppo_loss
# ### See it: where does PPO stop pushing?
#
# The loss for one answer, while its chance changes. 1 is where it was when the answer was written. For a good answer
# the line goes down until the chance has grown by 20%, and is flat from there: nothing more to gain in this batch.
# For a bad answer it is flat once the chance has shrunk by 20%. But if a bad answer became more likely, the loss
# keeps rising, so that mistakes are always corrected.
ratios = np.linspace(0.4, 1.8, 141)

for label, advantage in [("a good answer", 1.0), ("a bad answer", -1.0)]:
    plt.plot(ratios, [ppo_loss(np.log([r]), np.zeros(1), np.array([advantage])) for r in ratios], label=label)

for edge in (0.8, 1.2):
    plt.axvline(edge, color="gray", linestyle="--", linewidth=1)
plt.title("PPO's loss, with a clip of 0.2")
plt.xlabel("new chance ÷ old chance")
plt.ylabel("loss")
plt.legend(loc="center left")
plt.show()
