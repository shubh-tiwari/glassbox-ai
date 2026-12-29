"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: kv_cache_bytes
# ### See it: when does the cache fill the GPU?
#
# Your formula, drawn. The weights of an 8B model at FP16 take 16 GB, so a 24 GB card has about 8 GB left for the cache.
# Change `requests` and run it again.
import matplotlib.pyplot as plt

requests = 4
tokens = np.arange(0, 32_769, 512)

for precision in ["FP16", "INT8", "INT4"]:
    size = [kv_cache_bytes(32, 8, 128, int(t), requests, precision) / 1e9 for t in tokens]
    plt.plot(tokens, size, label=precision)

plt.axhline(8, color="gray", linestyle="--")
plt.text(300, 8.3, "8 GB left on the card")
plt.title(f"KV cache of {requests} requests, Llama-3-8B shape")
plt.xlabel("tokens in each request")
plt.ylabel("GB")
plt.legend()
plt.show()

# %% after: TinyAttention
# ### See it: what does the cache save?
#
# Both ways write the same tokens, one at a time. Without a cache, every new token makes all earlier keys and values
# again. The times are measured on your computer, right now.
import time

import matplotlib.pyplot as plt

n, dim = 160, 32
x = np.random.default_rng(0).normal(size=(n, dim))
slow, fast, cache = TinyAttention(dim), TinyAttention(dim), {}
without, with_cache = [], []

for t in range(n):
    start = time.perf_counter()
    slow.forward_full(x[: t + 1])
    without.append(1000 * (time.perf_counter() - start))

    start = time.perf_counter()
    fast.step(x[t], cache)
    with_cache.append(1000 * (time.perf_counter() - start))

plt.plot(without, label="without a cache")
plt.plot(with_cache, label="with a cache")
plt.title("Time for each new token")
plt.xlabel("token")
plt.ylabel("milliseconds")
plt.legend()
plt.show()

print(f"Keys and values made: {slow.projections:,} without a cache, {fast.projections:,} with one")

# %% after: TinyAttention
# ### See it: whom does each token look at?
#
# The weights your `step` uses, worked out again from its cache. Row 10 is what token 10 looks at. The upper right stays
# empty: when a token is processed, later ones are not in the cache yet. That is why no mask is needed.
layer, cache, weights = TinyAttention(16, seed=3), {}, np.full((24, 24), np.nan)
x = np.random.default_rng(3).normal(size=(24, 16))

for t in range(24):
    layer.step(x[t], cache)
    weights[t, : t + 1] = softmax(cache["k"] @ (x[t] @ layer.wq) / math.sqrt(16))

plt.figure(figsize=(4.6, 3.8))
plt.imshow(weights, cmap="Blues_r", vmin=0)
plt.colorbar(label="weight")
plt.grid(False)
plt.xlabel("earlier token")
plt.ylabel("new token")
plt.show()
