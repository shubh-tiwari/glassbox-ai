"""KV cache: its size, and a working one. Fill in every TODO, then run pytest."""

import math

import numpy as np

FLOAT_BYTES = {"FP32": 4, "FP16": 2, "BF16": 2}

# How each quantized format is stored. `group` is how many numbers share one scale;
# None means one scale for the whole vector. Scales and zero points are FP16 (2 bytes).
QUANTIZED = {
    "INT8": {"bits": 8, "group": None, "scale_bytes": 2, "zero_point_bytes": 0},
    "INT4": {"bits": 4, "group": 32, "scale_bytes": 2, "zero_point_bytes": 2},
}


def bytes_per_vector(head_dim: int, precision: str) -> int:
    """Bytes to store one key (or value) vector for one head."""
    # TODO 1. Float formats: head_dim × bytes per number.
    # TODO 2. Quantized formats: packed values (bits ÷ 8, rounded up)
    #         plus, for each group, one scale and one zero point.
    raise NotImplementedError("bytes_per_vector")


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, tokens: int, batch: int = 1, precision: str = "FP16") -> int:
    """Total KV cache size: a key and a value, per layer, per request, per token, per KV head."""
    # TODO 3. Multiply everything that has its own copy of a key and a value.
    raise NotImplementedError("kv_cache_bytes")


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class TinyAttention:
    """One causal self-attention layer with a single head."""

    def __init__(self, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.wq = rng.normal(size=(dim, dim)) / math.sqrt(dim)
        self.wk = rng.normal(size=(dim, dim)) / math.sqrt(dim)
        self.wv = rng.normal(size=(dim, dim)) / math.sqrt(dim)
        self.projections = 0  # how many key/value projections have been computed

    def forward_full(self, x: np.ndarray) -> np.ndarray:
        """No cache: recompute keys and values for all T tokens. x is [T, dim]; returns [T, dim]."""
        tokens = x.shape[0]
        q, k, v = x @ self.wq, x @ self.wk, x @ self.wv
        self.projections += tokens
        scores = q @ k.T / math.sqrt(self.dim)
        scores[np.triu_indices(tokens, k=1)] = -np.inf  # a token cannot look ahead
        return np.stack([softmax(row) @ v for row in scores])

    def step(self, x_new: np.ndarray, cache: dict) -> np.ndarray:
        """With a cache: process one new token. x_new is [dim]; returns [dim]; the cache grows by one row."""
        # TODO 4. Project x_new to a query, a key and a value. Count one projection.
        # TODO 5. Append the key and value to cache["k"] and cache["v"] (create them on the first call).
        # TODO 6. Score the query against every cached key (÷ √dim), softmax, and mix the cached values.
        #         Why is no causal mask needed here?
        raise NotImplementedError("step")