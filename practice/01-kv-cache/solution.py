"""KV cache: its size, and a working one. Reference answer."""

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
    if precision in FLOAT_BYTES:
        return head_dim * FLOAT_BYTES[precision]
    scheme = QUANTIZED[precision]
    payload = math.ceil(head_dim * scheme["bits"] / 8)
    groups = math.ceil(head_dim / (scheme["group"] or head_dim))
    metadata = groups * (scheme["scale_bytes"] + scheme["zero_point_bytes"])
    return payload + metadata


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, tokens: int, batch: int = 1, precision: str = "FP16") -> int:
    """Total KV cache size: a key and a value, per layer, per request, per token, per KV head."""
    return 2 * layers * batch * tokens * kv_heads * bytes_per_vector(head_dim, precision)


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
        q = x_new @ self.wq
        k = x_new @ self.wk
        v = x_new @ self.wv
        self.projections += 1
        cache["k"] = np.vstack([cache["k"], k]) if "k" in cache else k[None, :]
        cache["v"] = np.vstack([cache["v"], v]) if "v" in cache else v[None, :]
        # Every cached key is at or before this token, so no mask is needed.
        weights = softmax(cache["k"] @ q / math.sqrt(self.dim))
        return weights @ cache["v"]
