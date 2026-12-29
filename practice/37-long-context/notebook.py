"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: layer_mask
# ### See it: who looks at whom?
#
# Four layers for a text of 32 tokens. A row is a token, and the filled squares are what it looks at. A full layer
# fills the whole triangle: twice the text, four times the squares. The others look at a few tokens only, so their
# work grows in step with the text.
import matplotlib.pyplot as plt

patterns = {
    "full": {},
    "window of 6": {"window": 6},
    "6, every 4th": {"window": 6, "stride": 4},
    "6, one shared": {"window": 6, "shared": [0]},
}

figure, axes = plt.subplots(1, 4, sharey=True, figsize=(7.2, 2.5))
for axis, (name, options) in zip(axes, patterns.items()):
    mask = layer_mask(32, **options)
    axis.imshow(np.where(mask, 1.0, np.nan), cmap="Blues", vmin=0, vmax=1.4)
    axis.set_title(f"{name}: {mask.sum()}")
    axis.set_xlabel("looks at")
    axis.grid(False)
axes[0].set_ylabel("token")
plt.show()

# %% after: share_left
# ### See it: how much of a far fact is left?
#
# Eight layers, and a fact that is further and further away from the last token. The line shows your `share_left`, on
# a logarithmic scale. With full layers no distance is too far. The very first tokens even count most, because the
# tokens after them have little else to look at. Windows remember what is near better, but they pass a far fact on
# from hand to hand. It gets thinner until it no longer arrives: the line ends. A few full layers in between repair
# that.
length = 200
full, near = layer_mask(length), layer_mask(length, window=16)
stacks = {
    "8 full layers": [full] * 8,
    "6 windows, 2 full": [near, near, near, full] * 2,
    "8 windows of 16": [near] * 8,
}
distances = range(1, 200, 3)

for name, masks in stacks.items():
    shares = [share_left(masks, length - 1 - far)[-1] for far in distances]
    plt.semilogy(distances, [100 * s if s > 0 else np.nan for s in shares], label=name)

plt.title("Share of the last token that stems from the fact")
plt.xlabel("distance to the fact, in tokens")
plt.ylabel("%")
plt.legend()
plt.show()

# %% after: cache_bytes
# ### See it: what does the memory bill look like?
#
# The cache of one text in a model with 32 layers. With full layers it grows without end, and a single text of a
# million tokens needs 128 GiB. Windows of 4,096 stop growing once they are full. Eight full layers among them keep
# the whole text in view for about a quarter of the price.
lengths = [2**i for i in range(10, 21)]
models = {
    "32 full layers": [None] * 32,
    "8 full, 24 windows": [None] * 8 + [4096] * 24,
    "32 windows": [4096] * 32,
}

for name, windows in models.items():
    plt.loglog(lengths, [cache_bytes(n, windows) / 2**30 for n in lengths], marker="o", label=name)

plt.xticks(lengths[::2], [f"{n // 1024}K" for n in lengths[::2]])
plt.minorticks_off()
plt.title("Cache for one text")
plt.xlabel("tokens")
plt.ylabel("GiB")
plt.legend()
plt.show()
