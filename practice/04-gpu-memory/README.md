# 04 · GPU memory budget

One question decides most serving plans: **how many requests fit on this GPU at once?**

```
GPU memory = weights (loaded once) + KV cache × concurrent requests + reserve
```

## Part 1: count the weights

Fill in `transformer_params` and `weight_bytes` in `starter.py`.

A Llama-style decoder has no biases. Each block holds:

- attention: `W_Q` and `W_O` are `hidden × (heads · head_dim)`; `W_K` and `W_V` are `hidden × (kv_heads · head_dim)`
- an MLP of three matrices, each `hidden × mlp`
- two norm gains of `hidden` numbers each

Add the embedding table, one final norm, and the output layer (`vocab × hidden`, not shared with the embedding).

The tests check your count against three published models to the last parameter: 8,030,261,248 for Llama 3 8B.

## Part 2: one request's cache

Fill in `kv_bytes_per_request`: a key and a value, per layer, per KV head, per token. It grows with the length of the conversation; the weights do not.

## Part 3: how many fit

Fill in `max_requests`: take the reserve and the weights off the GPU, then divide what is left by one request's cache.

Things to notice in `expected.json`:

- On a 24 GiB card, an 8B model at FP16 serves 6 requests at full context. With 4-bit weights it serves 17.
- A 70B model at FP16 needs about 128 GiB for its weights alone, so it does not fit on one 80 GiB card at all.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Requests rarely use the whole context. Take a list of real lengths and find how many fit on average.
- Add a second GPU: the weights split across both, so what happens to the room for caches?
- Quantize the cache too (see exercise 01) and recompute.
