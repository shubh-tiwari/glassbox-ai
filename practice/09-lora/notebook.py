"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: lora_for_model
# ### See it: what does a higher rank cost?
#
# Your formula for a Llama-3-8B shape. The size grows in a straight line with the rank, and even rank 64 on all four
# projections stays below 1% of the model's 8 billion weights.
import matplotlib.pyplot as plt

ranks = [4, 8, 16, 32, 64]

for targets in ["qkvo", "qv"]:
    millions = [lora_for_model(4096, 32, 32, 8, 128, rank, targets) / 1e6 for rank in ranks]
    plt.plot(ranks, millions, marker="o", label=" + ".join(targets))
    plt.annotate(f"{millions[-1] / 8030:.2%} of the model", (ranks[-1], millions[-1]), xytext=(-8, 6), textcoords="offset points", ha="right")

plt.xticks(ranks)
plt.ylim(bottom=0)
plt.title("Numbers to train, Llama-3-8B shape")
plt.xlabel("rank")
plt.ylabel("millions")
plt.legend(title="adapters on")
plt.show()

# %% after: factor
# ### See it: what does a low rank keep?
#
# A 32 × 32 weight change with some structure and a little noise, and your best copy of it at three ranks. Rank 1 can
# only draw one pattern of rows and columns. A few more ranks bring back the shape, and mostly leave out the noise.
row, column = np.mgrid[0:32, 0:32] / 32
change = np.sin(7 * row + 5 * column**2) + 0.8 * np.cos(9 * row * column) + np.random.default_rng(0).normal(0, 0.15, size=(32, 32))

figure, axes = plt.subplots(1, 4, sharey=True, figsize=(7.2, 2.5))
for axis, rank in zip(axes, [None, 1, 2, 4]):
    if rank is None:
        shown = change
    else:
        b, a = factor(change, rank)
        shown = b @ a
    axis.imshow(shown, cmap="RdBu_r", vmin=-2, vmax=2)
    axis.set_title("the change" if rank is None else f"rank {rank}")
    axis.set_xlabel(f"{32 * 32 if rank is None else rank * 64:,} numbers")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
plt.show()

# %% after: relative_error
# ### See it: when does LoRA's bet pay off?
#
# How much of a change is missed at every rank. The structured one is almost complete after a few ranks. For pure noise
# every rank is as important as the next, so a low rank misses most of it.
noise = np.random.default_rng(1).normal(size=(32, 32))
ranks = range(1, 33)

for label, delta in [("pure noise", noise), ("the change above", change)]:
    missed = []
    for rank in ranks:
        b, a = factor(delta, rank)
        missed.append(100 * relative_error(delta, b @ a))
    plt.plot(ranks, missed, label=label)

plt.ylim(0, 100)
plt.title("Missed by the best copy of each rank")
plt.xlabel("rank (32 is the full matrix)")
plt.ylabel("% missed")
plt.legend()
plt.show()
