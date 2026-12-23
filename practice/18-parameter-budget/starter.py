"""Count every weight in a language model from its config, tensor by tensor.

Fill in every TODO, then run pytest. A config is a dict with these keys:
hidden, layers, heads, kv_heads, head_dim, mlp, vocab, tied, qk_norm, experts, active.
"""

from math import prod  # noqa: F401 (you will need it)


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
    # TODO 1. Start with the embedding table.
    # TODO 2. Add each layer's attention and norms.
    # TODO 3. Add its feed-forward layer, or one for each expert plus the router.
    # TODO 4. Finish with the last norm, and the output layer unless it is tied.
    raise NotImplementedError("tensor_shapes")


def count(shapes):
    """Total number of weights in a dict of shapes."""
    # TODO 5. Multiply out each shape (math.prod) and add them up.
    raise NotImplementedError("count")


def by_part(shapes):
    """Weights in each part: a dict with the keys embedding, attention, mlp, small and output.

    Norms of every kind and the router are "small". Experts are part of "mlp".
    """
    # TODO 6. Decide from each tensor's name which part it belongs to.
    raise NotImplementedError("by_part")


def used_per_token(config):
    """Weights that take part in one token. Each layer uses only `active` of its experts."""
    # TODO 7. Take away the experts that sit idle, in every layer.
    raise NotImplementedError("used_per_token")


def widest_model(config, budget):
    """The largest hidden size, in steps of head_dim, whose model has at most `budget` weights.

    At each size: heads = hidden / head_dim, and mlp = 3 x hidden. Everything else comes from config,
    except that kv_heads cannot be more than heads. Return 0 if even the smallest is too big.
    """
    # TODO 8. Try hidden = head_dim, 2 x head_dim, ... until the model no longer fits.
    raise NotImplementedError("widest_model")
