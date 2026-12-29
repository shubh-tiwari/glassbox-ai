"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: leftover
# ### See it: why the text stays the same
#
# Four words, a draft model that is wrong about them, and your two functions. The blue part of each bar is how often
# the word is guessed and kept. The orange part is how often it is drawn after a rejection. Together they reach the dot,
# the odds of the large model, for every word. Change `small` to anything that adds up to 1: the bars still reach the dots.
import matplotlib.pyplot as plt

words = ["the", "a", "this", "one"]
big = [0.5, 0.3, 0.15, 0.05]
small = [0.25, 0.6, 0.05, 0.1]

kept = [q * keep_chance(big, small, i) for i, q in enumerate(small)]
redrawn = [(1 - sum(kept)) * share for share in leftover(big, small)]

plt.bar(words, kept, width=0.6, label="guessed and kept")
plt.bar(words, redrawn, width=0.6, bottom=kept, label="drawn after a rejection")
plt.plot(words, big, "o", color="C2", markersize=9, label="odds of the large model")
plt.plot(words, small, "_", color="gray", markersize=34, markeredgewidth=2, label="odds of the draft model")
plt.grid(False, axis="x")
plt.ylabel("chance")
plt.legend()
plt.show()

# %% after: tokens_per_round
# ### See it: does the formula hold?
#
# The line is your formula, the dots are 3,000 real rounds of your `speculate` for each number of guesses. The two models
# are those from the chart above, where a guess survives 65% of the time. More guesses add less and less, because all
# earlier ones have to survive as well: the average never gets above the dashed line.
import random

rng = random.Random(0)
guesses = range(0, 11)
survive = sum(kept)
seen = [sum(len(speculate(lambda _: big, lambda _: small, [0], k, rng)) for _ in range(3000)) / 3000 for k in guesses]

plt.plot(guesses, [tokens_per_round(survive, k) for k in guesses], label="formula")
plt.plot(guesses, seen, "o", label="measured")
plt.axhline(1 / (1 - survive), color="gray", linestyle="--")
plt.ylim(0, 3.2)
plt.title("Tokens from one round")
plt.xlabel("guesses per round")
plt.ylabel("tokens")
plt.legend(loc="lower right")
plt.show()

# %% after: best_k
# ### See it: how far ahead should it guess?
#
# The speed-up when a draft pass costs a tenth of a large one. The dots mark your `best_k`. The better the draft, the
# further it pays to guess. With a weak draft, long guesses are mostly thrown away, and in the end it is slower than
# not guessing at all: below the dashed line. Change `cost` and run it again.
cost = 0.1
guesses = range(0, 21)

for number, chance in enumerate([0.9, 0.7, 0.5]):
    best = best_k(chance, cost)
    plt.plot(guesses, [speedup(chance, k, cost) for k in guesses], label=f"{chance:.0%} survive, best {best}")
    plt.plot(best, speedup(chance, best, cost), "o", color=f"C{number}", markersize=8)

plt.axhline(1, color="gray", linestyle="--")
plt.xticks(range(0, 21, 4))
plt.ylim(bottom=0)
plt.title("Times faster than the large model alone")
plt.xlabel("guesses per round")
plt.ylabel("speed-up")
plt.legend()
plt.show()
