"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: weight_bytes
# ### See it: which model fits on which card?
#
# The weights alone, for three model shapes and three precisions, from your two functions. The dashed lines are common
# cards. A bar that ends just before a line does not help much: the caches still need room beside it.
import matplotlib.pyplot as plt

shapes = {
    "Llama 3 8B": (128256, 4096, 32, 32, 8, 128, 14336),
    "Llama 2 7B": (32000, 4096, 32, 32, 32, 128, 11008),
    "Llama 2 70B": (32000, 8192, 80, 64, 8, 128, 28672),
}

for number, bits in enumerate([16, 8, 4]):
    rows = [i + 0.27 * (number - 1) for i in range(len(shapes))]
    sizes = [weight_bytes(transformer_params(*shape), bits) / GIB for shape in shapes.values()]
    bars = plt.barh(rows, sizes, height=0.24, label=f"{bits} bits")
    plt.bar_label(bars, fmt="%.0f", padding=3)

for card in [24, 80]:
    plt.axvline(card, color="gray", linestyle="--")
    plt.text(card + 1, -0.62, f"{card} GiB card")
plt.yticks(range(len(shapes)), shapes)
plt.ylim(2.5, -0.8)
plt.grid(False, axis="y")
plt.xlabel("GiB")
plt.legend(loc="center right")
plt.show()

# %% after: max_requests
# ### See it: what fills the card?
#
# An 8B model on a 24 GiB card, with a tenth kept free, and requests of 8,192 tokens. Each orange block is the cache of
# one request. Smaller weights do not only save memory, they turn into more users at the same time.
card, keep_free = 24 * GIB, 2.4 * GIB
params = transformer_params(*shapes["Llama 3 8B"])
one_cache = kv_bytes_per_request(32, 8, 128, 8192)

plt.figure(figsize=(7.2, 2.6))
for row, bits in enumerate([16, 8, 4]):
    model = weight_bytes(params, bits)
    users = max_requests(card, model, one_cache, keep_free)
    plt.barh(row, model / GIB, height=0.6, color="C0", label="weights" if row == 0 else None)
    for user in range(users):
        label = "one request" if row == user == 0 else None
        plt.barh(row, 0.9 * one_cache / GIB, left=(model + user * one_cache) / GIB, height=0.6, color="C1", label=label)
    plt.text(24.3, row, f"{users} requests", va="center")

plt.axvline(24, color="gray")
plt.axvline(21.6, color="gray", linestyle="--")
plt.yticks(range(3), ["16 bits", "8 bits", "4 bits"])
plt.xlim(0, 29)
plt.xticks(range(0, 25, 4))
plt.gca().invert_yaxis()
plt.grid(False)
plt.xlabel("GiB (kept free: right of the dashed line)")
plt.legend(loc="upper center", bbox_to_anchor=(0.42, 1.22), ncols=2)
plt.show()

# %% after: max_requests
# ### See it: what do longer conversations cost?
#
# The same cards, with longer and longer requests. Twice the tokens means about half
# the users. That is why the length of a conversation matters as much as the number of people.
lengths = [1024 * 2**i for i in range(8)]

for size, bits in [(80, 16), (24, 4), (24, 16)]:
    fit = [max_requests(0.9 * size * GIB, weight_bytes(params, bits), kv_bytes_per_request(32, 8, 128, n)) for n in lengths]
    shown = [(n, users) for n, users in zip(lengths, fit) if users > 0]
    plt.plot(*zip(*shown), marker="o", label=f"{size} GiB, {bits}-bit weights")

plt.xscale("log", base=2)
plt.yscale("log", base=2)
plt.xticks(lengths, [f"{n // 1024}K" for n in lengths])
plt.yticks([2**i for i in range(0, 10)], [2**i for i in range(0, 10)])
plt.title("Requests at the same time, 8B model")
plt.xlabel("tokens per request")
plt.ylabel("requests")
plt.legend()
plt.show()
