"""Count every weight in a language model from its config, tensor by tensor.

Reference answer. A config is a dict with these keys:
hidden, layers, heads, kv_heads, head_dim, mlp, vocab, tied, qk_norm, experts, active.
"""

from math import prod


def tensor_shapes(config):
    """Every tensor in the model, as a dict from name to shape. None has a bias.

    embed                    (vocab, hidden)
    layers.{i}.attn.q        (heads x head_dim, hidden)
    layers.{i}.attn.k, .v    (kv_heads x head_dim, hidden)
    layers.{i}.attn.o        (hidden, heads x head_dim)
    layers.{i}.attn.q_norm, .k_norm    (head_dim,)          only if qk_norm
    layers.{i}.norm1, .norm2           (hidden,)
    layers.{i}.mlp.gate, .up           (mlp, hidden)        if experts is 1
    layers.{i}.mlp.down                (hidden, mlp)        if experts is 1
    layers.{i}.experts.{e}.gate, .up, .down                 one set per expert, if experts > 1
    layers.{i}.router                  (experts, hidden)    if experts > 1
    norm                     (hidden,)
    output                   (vocab, hidden)                only if not tied
    """
    hidden, mlp = config["hidden"], config["mlp"]
    q = config["heads"] * config["head_dim"]
    kv = config["kv_heads"] * config["head_dim"]
    shapes = {"embed": (config["vocab"], hidden)}
    for i in range(config["layers"]):
        at = f"layers.{i}"
        shapes[f"{at}.attn.q"] = (q, hidden)
        shapes[f"{at}.attn.k"] = (kv, hidden)
        shapes[f"{at}.attn.v"] = (kv, hidden)
        shapes[f"{at}.attn.o"] = (hidden, q)
        if config["qk_norm"]:
            shapes[f"{at}.attn.q_norm"] = (config["head_dim"],)
            shapes[f"{at}.attn.k_norm"] = (config["head_dim"],)
        shapes[f"{at}.norm1"] = (hidden,)
        shapes[f"{at}.norm2"] = (hidden,)
        many = config["experts"] > 1
        for block in [f"{at}.experts.{e}" for e in range(config["experts"])] if many else [f"{at}.mlp"]:
            shapes[f"{block}.gate"] = (mlp, hidden)
            shapes[f"{block}.up"] = (mlp, hidden)
            shapes[f"{block}.down"] = (hidden, mlp)
        if many:
            shapes[f"{at}.router"] = (config["experts"], hidden)
    shapes["norm"] = (hidden,)
    if not config["tied"]:
        shapes["output"] = (config["vocab"], hidden)
    return shapes


def count(shapes):
    """Total number of weights in a dict of shapes."""
    return sum(prod(shape) for shape in shapes.values())


def by_part(shapes):
    """Weights in each part: a dict with the keys embedding, attention, mlp, small and output.

    Norms of every kind and the router are "small". Experts are part of "mlp".
    """
    totals = dict.fromkeys(["embedding", "attention", "mlp", "small", "output"], 0)
    for name, shape in shapes.items():
        if name == "embed":
            part = "embedding"
        elif name == "output":
            part = "output"
        elif "norm" in name or name.endswith("router"):
            part = "small"
        elif ".attn." in name:
            part = "attention"
        else:
            part = "mlp"
        totals[part] += prod(shape)
    return totals


def used_per_token(config):
    """Weights that take part in one token. Each layer uses only `active` of its experts."""
    expert = 3 * config["hidden"] * config["mlp"]
    return count(tensor_shapes(config)) - config["layers"] * (config["experts"] - config["active"]) * expert


def widest_model(config, budget):
    """The largest hidden size, in steps of head_dim, whose model has at most `budget` weights.

    At each size: heads = hidden / head_dim, and mlp = 3 x hidden. Everything else comes from config,
    except that kv_heads cannot be more than heads. Return 0 if even the smallest is too big.
    """
    best, hidden = 0, config["head_dim"]
    while True:
        heads = hidden // config["head_dim"]
        size = {**config, "hidden": hidden, "heads": heads, "kv_heads": min(config["kv_heads"], heads), "mlp": 3 * hidden}
        if count(tensor_shapes(size)) > budget:
            return best
        best, hidden = hidden, hidden + config["head_dim"]
