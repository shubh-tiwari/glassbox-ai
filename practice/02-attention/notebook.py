"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: attention
# ### See it: what does the mask hide?
#
# The same queries and keys, with and without `causal`. Row 5 is what token 5 takes from every token. Hidden tokens are
# left blank. What a row can no longer spend on later tokens goes to the earlier ones, so it still adds up to 1.
import matplotlib.pyplot as plt

rng = np.random.default_rng(4)
queries, keys, values = rng.normal(size=(3, 8, 16))

figure, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.6))
for axis, causal in [(left, False), (right, True)]:
    weights, _ = attention(queries, keys, values, causal)
    image = axis.imshow(np.where(weights > 0, weights, np.nan), cmap="Blues_r", vmin=0, vmax=1)
    axis.set_title("causal: only what came before" if causal else "no mask: everything")
    axis.set_xlabel("taken from token")
    axis.grid(False)
left.set_ylabel("token")
figure.colorbar(image, ax=[left, right], label="weight")
plt.show()

# %% after: attention
# ### See it: why divide by √D?
#
# Random queries and keys of growing size `D`. With the division, the strongest weight stays about the same. Without it,
# the scores grow with `D` until one token takes everything, and then almost no gradient is left to learn from.
sizes = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
divided, raw = [], []

for size in sizes:
    rng = np.random.default_rng(size)
    with_it, without_it = [], []
    for _ in range(25):  # 25 sets of 8 queries make 200 tries
        q, k = rng.normal(size=(2, 8, size))
        with_it.append(attention(q, k, k, causal=False)[0].max(axis=1))
        # Multiplying by √D first cancels the division inside `attention`.
        without_it.append(attention(q * math.sqrt(size), k, k, causal=False)[0].max(axis=1))
    divided.append(np.mean(with_it))
    raw.append(np.mean(without_it))

plt.plot(sizes, raw, marker="o", label="without ÷ √D")
plt.plot(sizes, divided, marker="o", label="with ÷ √D")
plt.xscale("log", base=2)
plt.xticks(sizes, sizes)
plt.ylim(0, 1.05)
plt.title("Strongest of 8 weights, average of 200 tries")
plt.xlabel("D")
plt.ylabel("weight")
plt.legend()
plt.show()

# %% after: previous_token_head
# ### See it: how sharp is your head?
#
# Your head at three strengths. At 1 it hardly prefers any token. At 20 a clean line appears just below the diagonal:
# every token looks at the one before it. Token 0 has nothing before it, so it looks at itself.
# Change `strengths` and run it again.
strengths = [1, 6, 20]

figure, axes = plt.subplots(1, len(strengths), sharey=True, figsize=(7.2, 2.8))
for axis, strength in zip(axes, strengths):
    q, k = previous_token_head(6, strength)
    weights, _ = attention(q, k, k)
    image = axis.imshow(np.where(weights > 0, weights, np.nan), cmap="Blues_r", vmin=0, vmax=1)
    axis.set_title(f"strength {strength}: {weights[5, 4]:.0%}")
    axis.set_xlabel("taken from token")
    axis.grid(False)
axes[0].set_ylabel("token")
figure.colorbar(image, ax=axes, label="weight", shrink=0.8)
plt.show()

print("The percentage is what the last token takes from the one before it.")
