"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: by_part
# ### See it: where are all the weights?
#
# Your count for four released models, as shares. The feed-forward layers take the largest part in every one of them.
# In the small model, the table of all tokens is a quarter of everything. In the large ones it hardly counts.
import matplotlib.pyplot as plt

common = {"kv_heads": 8, "head_dim": 128, "tied": False, "qk_norm": False, "experts": 1, "active": 1}
released = {
    "Qwen3 0.6B": {**common, "hidden": 1024, "layers": 28, "heads": 16, "mlp": 3072, "vocab": 151936, "tied": True, "qk_norm": True},
    "Llama 3.1 8B": {**common, "hidden": 4096, "layers": 32, "heads": 32, "mlp": 14336, "vocab": 128256},
    "Llama 3.1 70B": {**common, "hidden": 8192, "layers": 80, "heads": 64, "mlp": 28672, "vocab": 128256},
    "Mixtral 8x7B": {**common, "hidden": 4096, "layers": 32, "heads": 32, "mlp": 14336, "vocab": 32000, "experts": 8, "active": 2},
}
shares = {name: by_part(tensor_shapes(config)) for name, config in released.items()}
left = [0.0] * len(released)
for color, (label, keys) in enumerate([("feed-forward", ["mlp"]), ("attention", ["attention"]), ("token table and output", ["embedding", "output"])]):
    widths = [100 * sum(s[k] for k in keys) / sum(s.values()) for s in shares.values()]
    plt.barh(list(shares), widths, left=left, height=0.6, color=f"C{color}", label=label)
    left = [a + b for a, b in zip(left, widths)]
plt.gca().invert_yaxis()
plt.grid(False, axis="y")
plt.xlim(0, 100)
plt.xlabel("% of all weights")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=3, frameon=False)
plt.show()

# %% after: used_per_token
# ### See it: how much of the model does one token use?
#
# In a normal model, every weight takes part in every token. Mixtral has eight experts in each layer and uses two. So
# it has to store 47 billion weights, but calculates like a model with 13 billion.
stored = [count(tensor_shapes(config)) / 1e9 for config in released.values()]
used = [used_per_token(config) / 1e9 for config in released.values()]
spots = range(len(released))
for shift, label, values in [(-0.19, "stored", stored), (0.19, "used for one token", used)]:
    bars = plt.barh([s + shift for s in spots], values, height=0.34, label=label)
    plt.gca().bar_label(bars, fmt="%.1f", padding=3)
plt.yticks(spots, list(released))
plt.gca().invert_yaxis()
plt.grid(False, axis="y")
plt.xlim(0, 80)
plt.xlabel("billion weights")
plt.legend(loc="lower right")
plt.show()

# %% after: widest_model
# ### See it: deeper or wider?
#
# Your `widest_model` for growing budgets. Ten times as many weights make a model only about three times as wide,
# because the weights grow with the square of the width. And twice the layers cost about a third of the width.
budgets = [0.5e9, 1e9, 2e9, 4e9, 8e9, 16e9, 32e9]
base = {**released["Llama 3.1 8B"], "tied": True, "vocab": 128256}
for layers in [16, 32, 64]:
    plt.plot([b / 1e9 for b in budgets], [widest_model({**base, "layers": layers}, b) for b in budgets], marker="o", label=f"{layers} layers")
plt.xscale("log")
plt.xticks([b / 1e9 for b in budgets], [f"{b / 1e9:g}" for b in budgets])
plt.minorticks_off()
plt.ylim(bottom=0)
plt.title("Widest model for a budget")
plt.xlabel("billion weights")
plt.ylabel("hidden size")
plt.legend()
plt.show()
