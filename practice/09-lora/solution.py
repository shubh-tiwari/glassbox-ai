"""LoRA: change a big matrix by training two thin ones. Reference answer."""

import numpy as np


def lora_params(d_in, d_out, rank):
    """Numbers in one adapter: A is [rank, d_in], B is [d_out, rank]."""
    return rank * (d_in + d_out)


def lora_for_model(hidden, layers, heads, kv_heads, head_dim, rank, targets):
    """Trainable parameters with an adapter on the chosen projections ("q", "k", "v", "o") of every layer."""
    wide, narrow = heads * head_dim, kv_heads * head_dim
    shapes = {"q": (hidden, wide), "k": (hidden, narrow), "v": (hidden, narrow), "o": (wide, hidden)}
    return layers * sum(lora_params(*shapes[t], rank) for t in targets)


def factor(delta, rank):
    """The best rank-r factors of a weight change. Returns (B, A) with B @ A as close to delta as possible.

    Uses the SVD: keep the `rank` largest singular values.
    """
    u, s, vt = np.linalg.svd(delta, full_matrices=False)
    return u[:, :rank] * s[:rank], vt[:rank]


def relative_error(delta, approximation):
    """How much of the change is missed: ‖delta − approximation‖ ÷ ‖delta‖."""
    return float(np.linalg.norm(delta - approximation) / np.linalg.norm(delta))


class LoRALinear:
    """A frozen weight W with a trainable low-rank change: y = x · (W + (alpha / rank) · B · A)ᵀ."""

    def __init__(self, weight, rank, alpha, seed=0):
        """W is [d_out, d_in]. A starts as small random numbers and B as zeros, so the layer starts out unchanged."""
        d_out, d_in = weight.shape
        self.weight = weight
        self.scale = alpha / rank
        self.a = np.random.default_rng(seed).normal(0, 0.02, size=(rank, d_in))
        self.b = np.zeros((d_out, rank))

    def forward(self, x):
        """x is [n, d_in]. Go through A, then B, without ever building the full d_out × d_in change."""
        return x @ self.weight.T + self.scale * (x @ self.a.T) @ self.b.T

    def merged(self):
        """One ordinary weight matrix that does the same thing, for serving at no extra cost."""
        return self.weight + self.scale * self.b @ self.a
