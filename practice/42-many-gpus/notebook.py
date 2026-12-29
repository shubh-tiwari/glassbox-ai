"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: pipeline_schedule
# ### See it: who waits in a pipeline?
#
# Four GPUs, each with a quarter of the layers. Blue is forward, orange is back. With one large piece, only one GPU
# works at a time. Cut into eight pieces, the GPUs work side by side, and gaps remain only at the start, in the middle
# and at the end.
import matplotlib.pyplot as plt

figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.6))
for axis, pieces in zip(axes, [1, 8]):
    ahead, back, waiting = pipeline_schedule(4, pieces, forward=8 / pieces, backward=16 / pieces)
    for color, starts, length in [("C0", ahead, 8 / pieces), ("C1", back, 16 / pieces)]:
        for gpu, row in enumerate(starts):
            axis.broken_barh([(s, length - 0.2) for s in row], (gpu - 0.35, 0.7), color=color)
    axis.set(title=f"{pieces} piece{'s' if pieces > 1 else ''}: GPUs wait {100 * waiting:.0f}% of the time", yticks=range(4), yticklabels=[f"GPU {g}" for g in range(4)], xlim=(0, 98))
    axis.invert_yaxis()
    axis.grid(False, axis="y")
axes[1].set_xlabel("time")
plt.show()

# %% after: parameter_bytes
# ### See it: does the model fit?
#
# What one of 64 GPUs has to store to train a model with 70 billion weights. A plain copy on every GPU needs more than
# a terabyte, and no GPU has that. The optimizer is the largest part, so sharing it out helps most. Only when
# everything is shared, or the matrices are cut as well, does it fit into 80 GB.
plans = {
    "64 plain copies": (64, 1, "none"),
    "optimizer shared": (64, 1, "optimizer"),
    "8 copies x 8 parts, optimizer shared": (8, 8, "optimizer"),
    "everything shared": (64, 1, "all"),
}
sizes = [parameter_bytes(70e9, copies, matrix, 1, sharding) / 1e9 for copies, matrix, sharding in plans.values()]
bars = plt.barh(list(plans), sizes, height=0.6)
plt.gca().bar_label(bars, fmt="%.0f GB", padding=3)
plt.gca().invert_yaxis()
plt.grid(False, axis="y")
plt.xlim(0, 1300)
plt.title("Memory for the weights on one GPU")
plt.xlabel("GB")
plt.show()

# %% after: save_plan
# ### See it: what do failures cost?
#
# One GPU fails once in years. Among thousands, one fails every few hours, and all work since the last save is lost.
# Even with the best interval between saves, a large part of the time is lost if a save takes long. At 100%, the run
# no longer gets ahead at all.
fleets = [256, 1024, 4096, 16_384, 65_536]
for minutes in [1, 6, 30]:
    plt.plot(fleets, [min(100, 100 * save_plan(gpus, minutes / 60)[1]) for gpus in fleets], marker="o", label=f"a save takes {minutes} min")
plt.xscale("log")
plt.xticks(fleets, [f"{n:,}" for n in fleets])
plt.minorticks_off()
plt.ylim(bottom=0)
plt.title("Time that is lost, with the best interval")
plt.xlabel("GPUs")
plt.ylabel("%")
plt.legend()
plt.show()
