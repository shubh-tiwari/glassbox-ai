"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: best_split
# ### See it: large model or much text?
#
# Three budgets of operations. Further right the model is larger, and there is less left for reading text. Too small,
# and it cannot hold what it reads. Too large, and it reads too little. Your `best_split` marks the lowest point. Ten
# times the budget moves it to a model about three times larger, reading about three times more.
import matplotlib.pyplot as plt

sizes = np.logspace(8.5, 12.5, 200)

for number, budget in enumerate([1e22, 1e23, 1e24]):
    n, d = best_split(CHINCHILLA, budget)
    label = f"$10^{{{22 + number}}}$: {n / 1e9:.0f}B, {d / n:.0f} tokens per parameter"
    plt.plot(sizes, loss(CHINCHILLA, sizes, budget / (TRAIN_FLOP * sizes)), label=label)
    plt.plot(n, loss(CHINCHILLA, n, d), "o", color=f"C{number}", markersize=8)

plt.xscale("log")
plt.ylim(1.9, 2.8)
plt.title("Loss for a fixed budget")
plt.xlabel("parameters")
plt.ylabel("loss")
plt.legend(title="operations", loc="upper left")
plt.show()

# %% after: fit
# ### See it: can small runs predict a large one?
#
# 30 small runs, each off by about 1%, and the law your `fit` finds in them. The lines show the best
# split at every budget. Among the runs both agree. Far beyond them the orange line, the one you would bet on, promises
# too much: 1% of noise has become an error of 0.14. Try `seed` 0, where luck is on your side, and less `noise`.
noise = 0.01
seed = 2
rng = np.random.default_rng(seed)

run_sizes = 10 ** rng.uniform(8, 9.5, 30)
run_tokens = run_sizes * 10 ** rng.uniform(0.3, 2.3, 30)
run_losses = loss(CHINCHILLA, run_sizes, run_tokens) * (1 + noise * rng.normal(size=30))
found = fit(run_sizes, run_tokens, run_losses)

budgets = np.logspace(18, 25, 50)
plt.plot(budgets, [loss(CHINCHILLA, *best_split(CHINCHILLA, b)) for b in budgets], label="truth")
plt.plot(budgets, [loss(found, *best_split(found, b)) for b in budgets], "--", label="your fit")
plt.plot(TRAIN_FLOP * run_sizes * run_tokens, run_losses, "o", color="C2", markersize=4, label="small runs")
plt.xscale("log")
plt.title("Loss at the best split")
plt.xlabel("operations")
plt.ylabel("loss")
plt.legend()
plt.show()

# %% after: cheapest_size
# ### See it: what does it cost over a whole life?
#
# Every point is a model that reaches the same loss. The small ones have to train for much longer. If hardly anyone uses
# the model, that is all that counts. With more traffic, each written token costs more on a large model, and the cheapest
# size, marked by a dot, moves to the left.
goal = 2.0
sizes = np.logspace(9.86, 11.5, 80)
training = np.array([tokens_to_reach(CHINCHILLA, goal, n) for n in sizes])

for number, written in enumerate([1e13, 1e12, 0]):
    plt.loglog(sizes / 1e9, life_dollars(sizes, training, written) / 1e6, label=f"writes {written / 1e12:.0f} trillion tokens")
    best = cheapest_size(CHINCHILLA, goal, sizes, written)
    plt.plot(best / 1e9, life_dollars(best, tokens_to_reach(CHINCHILLA, goal, best), written) / 1e6, "o", color=f"C{number}", markersize=8)

plt.title(f"Training and writing, for a loss of {goal}")
plt.xlabel("billion parameters")
plt.ylabel("million dollars")
plt.legend()
plt.show()
