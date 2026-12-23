"""How many requests fit on one GPU: weights once, a KV cache per request. Reference answer."""

GIB = 2**30


def transformer_params(vocab: int, hidden: int, layers: int, heads: int, kv_heads: int, head_dim: int, mlp: int) -> int:
    """Parameter count of a Llama-style decoder: no biases, RMSNorm, three-matrix SwiGLU MLP, untied output layer."""
    attention = (
        hidden * heads * head_dim  # W_Q
        + 2 * hidden * kv_heads * head_dim  # W_K and W_V (smaller with grouped-query attention)
        + heads * head_dim * hidden  # W_O
    )
    block = attention + 3 * hidden * mlp + 2 * hidden  # + MLP + two norm gains
    embedding = vocab * hidden
    output_layer = vocab * hidden
    return embedding + layers * block + hidden + output_layer  # + the final norm


def weight_bytes(params: int, bits: int) -> float:
    """Memory for the weights at a nominal bit width (16 for FP16, 4 for 4-bit)."""
    return params * bits / 8


def kv_bytes_per_request(layers: int, kv_heads: int, head_dim: int, tokens: int, bytes_per_number: int = 2) -> int:
    """One request's KV cache: a key and a value per layer, per KV head, per token."""
    return 2 * layers * kv_heads * head_dim * bytes_per_number * tokens


def max_requests(gpu_bytes: float, weights: float, kv_per_request: float, reserve_bytes: float = 0) -> int:
    """Concurrent requests that fit. The weights are loaded once; each request adds one KV cache."""
    room = gpu_bytes - reserve_bytes - weights
    return max(0, int(room // kv_per_request))
