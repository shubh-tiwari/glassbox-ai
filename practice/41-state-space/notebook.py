"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: influence
# ### See it: what is left of each word?
#
# A text of 100 tokens, and how much each one still counts in the final state. A fast cell only knows the end. A slow
# cell reaches further back, but every token counts for little: look at the scales. The third cell may choose: it
# takes in the two important tokens, at 10 and 60, and almost nothing of the filler. So they are still there at the
# end.
import matplotlib.pyplot as plt

important = np.zeros(100, dtype=bool)
important[[10, 60]] = True
weights = influence(keep_table([4, 40, 40], [False, False, True], important))

figure, axes = plt.subplots(1, 3)
for axis, column, title in zip(axes, weights.T, ["fast (4)", "slow (40)", "slow, may choose"]):
    axis.bar(range(100), 100 * column, width=1.0)
    axis.set(title=title, xlabel="token", xticks=[10, 60])
    axis.grid(False, axis="x")
axes[0].set_ylabel("% of the final state")
plt.show()

# %% after: read_in_rounds
# ### See it: how can a loop run in parallel?
#
# Reading token by token takes as many steps as there are tokens. Your `read_in_rounds` joins neighbours, then pairs,
# then fours, all at the same time. A thousand tokens need ten rounds. The results are the same, and that is what
# makes these models fast to train on a GPU.
lengths = [2**i for i in range(1, 13)]
rounds = [read_in_rounds(np.zeros((n, 1)), np.full((n, 1), 0.5))[1] for n in lengths]
plt.loglog(lengths, lengths, marker="o", label="token by token")
plt.loglog(lengths, rounds, marker="o", label="in rounds")
plt.title("Steps that have to wait for each other")
plt.xlabel("tokens")
plt.ylabel("steps")
plt.legend()
plt.show()

# %% after: answer
# ### See it: how far back can it remember?
#
# One fact with 8 possible values, then only filler. At the end, your readout has to tell the fact from 24 numbers. If
# all tokens are treated alike, the fact is nearly gone after 50 tokens, and what remains is guessing, the dashed
# line. Cells that may skip the filler still have it after 800.
def remembered(choosy, tokens, texts=800, cells=24):
    rng = np.random.default_rng(1)
    table = rng.normal(size=(20, cells))
    speeds = 32 ** (np.arange(cells) / (cells - 1))
    marked = np.arange(tokens) == 0
    share = influence(keep_table(speeds, np.full(cells, choosy), marked))
    ids = np.where(marked, rng.integers(0, 8, (texts, tokens)), rng.integers(8, 20, (texts, tokens)))
    final = np.array([(share * table[row]).sum(axis=0) for row in ids])
    half = texts // 2
    readout = fit_readout(final[:half], ids[:half, 0], 8)
    return 100 * np.mean(answer(final[half:], readout) == ids[half:, 0])


gaps = [10, 25, 50, 100, 200, 400, 800]
for label, choosy in [("cells may choose", True), ("all tokens alike", False)]:
    plt.plot(gaps, [remembered(choosy, n) for n in gaps], marker="o", label=label)
plt.axhline(12.5, color="gray", linestyle="--", linewidth=1)
plt.xscale("log")
plt.xticks(gaps, gaps)
plt.minorticks_off()
plt.ylim(0, 105)
plt.title("Texts whose fact can still be read")
plt.xlabel("tokens in the text")
plt.ylabel("%")
plt.legend(loc="center right")
plt.show()
