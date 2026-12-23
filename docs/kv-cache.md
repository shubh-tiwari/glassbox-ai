# KV cache

Source: `packages/inference-core/src/cache/` · tests: `packages/inference-core/test/kv-cache.test.ts`

## Formula

```
KV = 2 × L × B × S × H_kv × bytesPerVector
```

| Symbol | Meaning |
|---|---|
| 2 | one K and one V vector |
| L | layers |
| B | batch (concurrent requests) |
| S | context length in tokens |
| H_kv | KV heads (= query heads for MHA, 1 for MQA, a divisor in between for GQA) |
| bytesPerVector | storage for one head's K (or V) vector of D elements |

### bytesPerVector

| Precision | bytesPerVector |
|---|---|
| FP32 | D × 4 |
| FP16, BF16 | D × 2 |
| INT8, INT4 | ⌈D × bits / 8⌉ + ⌈D / groupSize⌉ × (scaleBytes + zeroPointBytes) |

Quantized formats are **not** their nominal width: each group of elements also stores a scale and optionally a zero point. Sub-byte payloads are packed and rounded up per vector; a partial last group still carries full metadata.

### Default quantization schemes (assumptions)

These are simulator defaults, not a description of a particular engine. Both are adjustable in the UI.

| | bits | group | scale | zero point | D = 128 → bytes | vs nominal |
|---|---|---|---|---|---|---|
| INT8 | 8 | one per head vector (D) | FP16, 2 B | none | 128 + 2 = 130 | +1.6% |
| INT4 | 4 | 32 | FP16, 2 B | FP16, 2 B | 64 + 16 = 80 | +25% |

So INT4 is 3.2× smaller than FP16 at D = 128, not 4×.

## Hand-checked examples (all in the test suite)

| Shape | Setting | Result |
|---|---|---|
| Llama-2-7B (L 32, H_kv 32, D 128) | FP16 | 2·32·32·128·2 = 524,288 B = 0.5 MiB per token; 4,096 tokens = 2 GiB |
| Llama-3-8B (L 32, H_kv 8, D 128) | FP16 | 128 KiB per token, exactly ¼ of the MHA shape |
| Llama-2-70B (L 80, H_kv 8, D 128) | FP16, B 8, S 4,096 | 10,737,418,240 B = 10 GiB |
| L 32, H_kv 32, D 128 | INT8 | 130 B per vector, 2·32·32·130 = 266,240 B per token |

## Validation

`validateKvCacheConfig` enforces the spec's control ranges (L 12–80, H_kv 1–64, D 64–256, B 1–64, S 128–32,768). `estimateKvCache` itself accepts any positive-integer shape and **throws** on malformed input rather than returning a number. The largest in-range configuration (≈2.2 × 10¹³ B) stays a safe integer.

## The drawer machine

- One drawer = one request. Stack length = that request's bytes ÷ the range knob's full scale.
- The range knob steps 1 MiB × 4ᵏ (1 MiB … 1 TiB) and picks the smallest range that holds one full request, so a full drawer is always 25–100% of scale. The drawing is never log-scaled.
- Card edges are drawn every 2ⁿ tokens so at most 48 are shown; the legend states n.
- Tabs on the newest cards = H_kv. The shaded band on each card = metadata share of its bytes.
- Animation only chooses how many tokens are filed: prefill files the whole prompt at once, decode adds one token per step, and finishing frees the drawer.

## Limitations

- Assumes the full context is reserved per request. Block-based allocation (PagedAttention) is not modelled yet.
- No prefix sharing, eviction or offload yet.
- Weights, activations and GPU capacity belong to the GPU serving bench (planned).
