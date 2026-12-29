"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: nf4_levels
# ### See it: levels where the weights are
#
# The curve shows how often weights of each size appear. Each line is one level that a 4-bit code can stand for. Evenly
# spaced levels spend as many on the rare large weights as on the common small ones. Your NF4 levels crowd together in
# the middle, where most weights are.
import matplotlib.pyplot as plt

even = np.linspace(-1, 1, 15)
place = np.linspace(-1.1, 1.1, 300)
curve = np.exp(-((place * 2.4) ** 2) / 2)  # the largest of 64 weights is about 2.4 times the usual size

figure, axes = plt.subplots(2, 1, sharex=True)
for axis, levels, title in [(axes[0], even, "15 even levels"), (axes[1], nf4_levels(), "NF4: 16 levels")]:
    axis.plot(place, curve, color="C0")
    axis.vlines(levels, 0, np.interp(levels, place, curve), color="C1")
    axis.set_title(title)
    axis.set_yticks([])
    axis.set_ylim(bottom=0)
    axis.grid(False)
axes[1].set_xlabel("weight, as a share of the largest in its block")
plt.show()

# %% after: bits_per_weight
# ### See it: what does a smaller block buy?
#
# Every dot is a block size: small blocks follow the weights more closely, but need more scales. Squeezing the scales to
# 8 bits moves the whole line to the left and costs almost no precision. That is why QLoRA can afford blocks of 64.
weights = np.random.default_rng(0).normal(size=2**15)
blocks = [16, 32, 64, 128, 256]

for double, label in [(False, "32-bit scales"), (True, "squeezed scales")]:
    off, bits = [], []
    for block in blocks:
        codes, scales = quantize(weights, block, nf4_levels())
        back = dequantize(codes, squeeze_scales(scales) if double else scales, block, nf4_levels())
        off.append(100 * np.linalg.norm(back - weights) / np.linalg.norm(weights))
        bits.append(bits_per_weight(block, double))
        if not double:
            plt.annotate(f"{block}", (bits[-1], off[-1]), xytext=(5, 5), textcoords="offset points")
    plt.plot(bits, off, marker="o", label=label)

plt.ylim(0, 12)
plt.title("Rounding error by storage, for blocks of 16 to 256")
plt.xlabel("bits per weight, scales included")
plt.ylabel("% error")
plt.legend(loc="lower right")
plt.show()

# %% after: QLoRALinear
# ### See it: can an adapter learn on rounded weights?
#
# Your layer learns a new task whose change has rank 2. The 4-bit weights stay as they are. Rank 1 is too small for the
# task. Rank 2 gets down to about the dashed line, the error that rounding alone would leave. Rank 8 goes further below
# it: the extra room repairs some of the rounding.
rng = np.random.default_rng(5)
start = rng.normal(size=(24, 24)) / 3
wanted = start + rng.normal(size=(24, 2)) @ rng.normal(size=(2, 24)) / 8

for rank in [1, 2, 8]:
    layer, rng = QLoRALinear(start, rank, np.random.default_rng(1), block=64), np.random.default_rng(2)
    off = []
    for step in range(3001):
        if step % 50 == 0:
            off.append(100 * np.linalg.norm(layer.frozen() + layer.B @ layer.A - wanted) / np.linalg.norm(wanted))
        x = rng.normal(size=24)
        dB, dA, _ = layer.backward((layer.forward(x) - wanted @ x) / 24)
        layer.B -= 0.2 * dB
        layer.A -= 0.2 * dA
    plt.plot(range(0, 3001, 50), off, label=f"rank {rank}")

rounding = 100 * np.linalg.norm(layer.frozen() - start) / np.linalg.norm(wanted)
plt.axhline(rounding, color="gray", linestyle="--")
plt.ylim(bottom=0)
plt.title("Distance from the wanted layer")
plt.xlabel("step")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: finetune_gib
# ### See it: where does the memory go?
#
# Fine-tuning a model with 8 billion weights, in three ways. Training every weight needs its gradient and Adam's two
# averages as well. LoRA only trains 20 million numbers, so nearly all that is left are the frozen weights. QLoRA then
# stores those in 4 bits. A 24 GB card has room for the last two, before the activations.
ways = {
    "train everything": (0, 0, 8e9),
    "LoRA": (0, 8e9, 2e7),
    "QLoRA": (8e9, 0, 2e7),
}
frozen = [finetune_gib(q, k, 0, 64, True) for q, k, _ in ways.values()]
trained = [finetune_gib(0, 0, t, 64, True) for _, _, t in ways.values()]

plt.figure(figsize=(7.2, 2.4))
plt.barh(list(ways), frozen, height=0.6, label="frozen weights")
bars = plt.barh(list(ways), trained, height=0.6, left=frozen, label="numbers in training")
plt.bar_label(bars, [f"{a + b:.1f} GiB" for a, b in zip(frozen, trained)], padding=5)
plt.gca().invert_yaxis()
plt.xlim(0, 140)
plt.grid(False, axis="y")
plt.xlabel("GiB")
plt.legend(loc="lower right")
plt.show()
