"""How many requests fit on one GPU: weights once, a KV cache per request. Fill in every TODO, then run pytest."""

GIB = 2**30


def transformer_params(vocab: int, hidden: int, layers: int, heads: int, kv_heads: int, head_dim: int, mlp: int) -> int:
    """Parameter count of a Llama-style decoder: no biases, RMSNorm, three-matrix SwiGLU MLP, untied output layer."""
    # TODO 1. Attention: W_Q and W_O are hidden × (heads · head_dim); W_K and W_V are hidden × (kv_heads · head_dim).
    # TODO 2. One block = attention + three MLP matrices (hidden × mlp) + two norm gains (hidden each).
    # TODO 3. Model = embedding + layers × block + final norm + output layer.
    raise NotImplementedError("transformer_params")


def weight_bytes(params: int, bits: int) -> float:
    """Memory for the weights at a nominal bit width (16 for FP16, 4 for 4-bit)."""
    # TODO 4. params × bits ÷ 8
    raise NotImplementedError("weight_bytes")


def kv_bytes_per_request(layers: int, kv_heads: int, head_dim: int, tokens: int, bytes_per_number: int = 2) -> int:
    """One request's KV cache: a key and a value per layer, per KV head, per token."""
    # TODO 5. A key and a value, per layer, per KV head, per token.
    raise NotImplementedError("kv_bytes_per_request")


def max_requests(gpu_bytes: float, weights: float, kv_per_request: float, reserve_bytes: float = 0) -> int:
    """Concurrent requests that fit. The weights are loaded once; each request adds one KV cache."""
    # TODO 6. Take the reserve and the weights off the GPU's memory; divide what is left by one request's KV cache.
    #         Round down, and never return a negative number.
    raise NotImplementedError("max_requests")
