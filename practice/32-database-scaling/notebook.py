"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: moved
# ### See it: what moves when you add a shard?
#
# 3,000 customers, and one shard more. If the shard is the remainder of a division, nearly everyone has to move. On
# your ring, only those move who now belong to the new shard. That is the least possible, and it gets less the more
# shards there are.
import matplotlib.pyplot as plt

people = [f"customer-{i}" for i in range(3000)]
before_counts = [2, 4, 8, 16]
divided, ringed = [], []
for shards in before_counts:
    divided.append(100 * moved(people, lambda k: by_remainder(k, shards), lambda k: by_remainder(k, shards + 1)) / len(people))
    small, large = Ring(shards), Ring(shards + 1)
    ringed.append(100 * moved(people, small.find, large.find) / len(people))

for shift, label, values in [(-0.19, "remainder", divided), (0.19, "ring", ringed)]:
    bars = plt.bar([i + shift for i in range(4)], values, width=0.34, label=label)
    plt.gca().bar_label(bars, fmt="%.0f%%", padding=3)
plt.xticks(range(4), [f"{n} to {n + 1}" for n in before_counts])
plt.ylim(0, 115)
plt.grid(False, axis="x")
plt.title("Customers who move")
plt.xlabel("shards")
plt.ylabel("%")
plt.legend(loc="upper left", ncols=2)
plt.show()

# %% after: moved
# ### See it: why does a shard need many places?
#
# Eight shards on a ring. With a single place each, the pieces of the circle are of very different size, and one shard
# gets far more than its share. With more places, luck evens out. The bars show how the customers spread, and the
# dashed line is an equal share.
figure, axes = plt.subplots(1, 3, sharey=True)
for axis, points in zip(axes, [1, 10, 200]):
    ring, load = Ring(8, points), [0] * 8
    for key in people:
        load[ring.find(key)] += 1
    axis.bar(range(8), [100 * n / len(people) for n in load], width=0.7)
    axis.axhline(12.5, color="gray", linestyle="--", linewidth=1)
    axis.set(title=f"{points} place{'s' if points > 1 else ''} each", xlabel="shard", xticks=range(8))
    axis.grid(False, axis="x")
axes[0].set_ylabel("% of the customers")
plt.show()

# %% after: machine_load
# ### See it: which question does not scale?
#
# 20,000 reads per second, and more and more shards. If every question knows its shard, twice the shards halve the
# load. If one read in five has to ask all shards, more shards help less and less, since every one of them has to work
# on it. If all reads do, more shards are nearly useless.
numbers = [1, 2, 4, 8, 16, 32]
for share in [0, 0.2, 1]:
    loads = [100 * machine_load(20_000, 1000, n, 3, 0.0001, 0.0002, share) for n in numbers]
    plt.plot(numbers, loads, marker="o", label=f"{100 * share:.0f}% of the reads ask all shards")
plt.xscale("log")
plt.xticks(numbers, numbers)
plt.minorticks_off()
plt.ylim(bottom=0)
plt.title("How busy is one machine?")
plt.xlabel("shards")
plt.ylabel("% of the time")
plt.legend(loc="center right", bbox_to_anchor=(1, 0.52))
plt.show()
