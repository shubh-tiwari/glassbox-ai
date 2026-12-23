# 01 · KV cache

Build the thing the visualizer draws: first its size, then the cache itself.

## Part 1: how big is it?

Fill in `bytes_per_vector` and `kv_cache_bytes` in `starter.py`.

- Every token stores one **key** and one **value** vector, in every layer, for every KV head.
- A float vector takes `head_dim × bytes per number`.
- A quantized vector takes its packed values plus a **scale** (and sometimes a **zero point**) for each group of numbers.

```
KV bytes = 2 × layers × batch × tokens × kv_heads × bytes_per_vector
```

Check: a Llama-3-8B shape (32 layers, 8 KV heads, head size 128) at FP16 with 8,192 tokens is exactly 1 GiB per request.

## Part 2: make generation use it

`TinyAttention` is one causal attention layer in NumPy. `forward_full` is written for you: it recomputes every key and value each time it is called.

Fill in `step`, which processes **one new token**:

1. Project the new token to a query, a key and a value.
2. Append the key and value to the cache.
3. Score the query against every cached key, softmax, and mix the cached values.

The tests check two things:

- `step` gives the same output as recomputing everything from scratch.
- Generating 12 tokens costs 12 key/value projections with the cache, and 78 without it.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Add a `batch` dimension: one cache per request.
- Store the cache as `float16` and measure how far the output moves from `float32`.
- Support several KV heads shared between query heads (GQA).
