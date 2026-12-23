"""LoRA: change a big matrix by training two thin ones. Fill in every TODO, then run pytest."""

import numpy as np


def lora_params(d_in, d_out, rank):
    """Numbers in one adapter: A is [rank, d_in], B is [d_out, rank]."""
    # TODO 1. Count the numbers in A and in B.
    raise NotImplementedError("lora_params")


def lora_for_model(hidden, layers, heads, kv_heads, head_dim, rank, targets):
    """Trainable parameters with an adapter on the chosen projections ("q", "k", "v", "o") of every layer."""
    # TODO 2. Find each projection's (d_in, d_out). q and o use heads · head_dim; k and v use kv_heads · head_dim.
    # TODO 3. Add up the adapters of one layer and multiply by the number of layers.
    raise NotImplementedError("lora_for_model")


def factor(delta, rank):
    """The best rank-r factors of a weight change. Returns (B, A) with B @ A as close to delta as possible.

    Uses the SVD: keep the `rank` largest singular values.
    """
    # TODO 4. Take np.linalg.svd(delta, full_matrices=False) and keep the first `rank` components.
    # TODO 5. Fold the singular values into B, so that B @ A is the approximation.
    raise NotImplementedError("factor")


def relative_error(delta, approximation):
    """How much of the change is missed: ‖delta − approximation‖ ÷ ‖delta‖."""
    # TODO 6. Norm of the difference divided by the norm of delta.
    raise NotImplementedError("relative_error")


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
        # TODO 7. The frozen path x · Wᵀ, plus scale × ((x · Aᵀ) · Bᵀ).
        raise NotImplementedError("forward")

    def merged(self):
        """One ordinary weight matrix that does the same thing, for serving at no extra cost."""
        # TODO 8. W + scale × (B · A)
        raise NotImplementedError("merged")
