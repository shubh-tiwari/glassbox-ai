"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: from_codes
# ### See it: what is left of a number?
#
# Every number on the way in, and what comes back out of your codes. With 2 bits only three values are left. Every
# further bit halves the steps, and the stairs come closer to the dashed line.
import matplotlib.pyplot as plt

numbers = np.linspace(-1, 1, 801)

figure, axes = plt.subplots(1, 3, sharey=True, figsize=(7.2, 2.8))
for axis, bits in zip(axes, [2, 3, 4]):
    levels = level_grid(-1, 1, bits, shifted=False)
    axis.plot(numbers, numbers, "--", color="gray", linewidth=1)
    axis.plot(numbers, from_codes(to_codes(numbers, levels), levels))
    axis.set(title=f"{bits} bits: {levels.top + 1} levels", xlabel="before")
axes[0].set_ylabel("after")
plt.show()

# %% after: quantize_rows
# ### See it: what does one outlier do?
#
# The rounding error of a row of 1,000 weights, with and without a single weight ten times larger than the rest. The
# levels have to reach the outlier, so the others share the few that are left near 0. Here that costs about three bits.
# Change `outlier` and run it again.
outlier = 10

row = np.random.default_rng(0).normal(size=(1, 1000))
row_with = np.append(row, [[outlier * np.abs(row).max()]], axis=1)
bits = range(2, 9)

for label, one in [(f"with one weight {outlier} times larger", row_with), ("1,000 ordinary weights", row)]:
    errors = [np.sqrt(np.mean((quantize_rows(one, b) - one)[:, :1000] ** 2)) for b in bits]
    plt.semilogy(bits, errors, marker="o", label=label)

plt.title("Average error of the ordinary weights")
plt.xlabel("bits")
plt.ylabel("error (weights are about 1)")
plt.legend()
plt.show()

# %% after: round_for_answers
# ### See it: closer weights or closer answers?
#
# The error of a layer's answers for inputs it has not seen. `quantize_rows` keeps every weight as close as it can.
# `round_for_answers` lets weights move to make up for each other. The inputs here depend on each other, as they do in
# real models, and that is what it uses.
rng = np.random.default_rng(4)
mixed = np.maximum(0, rng.normal(size=(600, 6)) @ rng.normal(size=(6, 32)))
seen, unseen = mixed[:300], mixed[300:]
layer = rng.normal(size=(16, 32))
bits = [2, 3, 4, 5, 6]


def answers_off(stored):
    return 100 * np.linalg.norm(unseen @ (stored - layer).T) / np.linalg.norm(unseen @ layer.T)


for shift, label, off in [
    (-0.2, "nearest level", [answers_off(quantize_rows(layer, b)) for b in bits]),
    (0.2, "rounded for the answers", [answers_off(round_for_answers(layer, b, seen)) for b in bits]),
]:
    bars = plt.bar(np.array(bits) + shift, off, width=0.36, label=label)
    plt.bar_label(bars, fmt="%.1f", padding=2)

plt.xticks(bits)
plt.grid(False, axis="x")
plt.ylim(0, 75)
plt.title("Error of the answers")
plt.xlabel("bits")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: tokens_per_second
# ### See it: when do fewer bits stop helping?
#
# Your formula for 8 billion weights on a card that reads 1 TB and calculates 100 trillion operations per second. With
# few answers at once, reading the weights takes longest, and fewer bits help a lot. With many, calculating does, and
# all three lines meet.
batches = [1, 2, 4, 8, 16, 32, 64, 128, 256]

for bits in [4, 8, 16]:
    plt.loglog(batches, [tokens_per_second(8e9, bits, b, 1e12, 1e14) for b in batches], marker="o", label=f"{bits} bits")

plt.xticks(batches, batches)
plt.minorticks_off()
plt.title("Tokens per second, all answers together")
plt.xlabel("answers at once")
plt.ylabel("tokens per second")
plt.legend()
plt.show()
