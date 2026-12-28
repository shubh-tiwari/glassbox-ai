# 26 · QLoRA

Store a weight matrix in 4 bits, then train an adapter on top of it. All of it is plain NumPy: this is what libraries such as bitsandbytes and PEFT do for every layer.

## Part 1: sixteen levels

Fill in `nf4_levels` in `starter.py`. NF4 puts its levels at evenly spaced quantiles of a normal distribution, because trained weights are roughly bell-shaped. There are 7 negative levels, 0, and 8 positive ones.

## Part 2: store a block

Fill in `quantize`, `dequantize`, `pack` and `unpack`. Weights that share a block share one scale, their largest absolute value. What is stored is a code from 0 to 15, and two codes fit in one byte.

## Part 3: squeeze the scales too

Fill in `squeeze_scales` and `bits_per_weight`. This is double quantization:

```
4 bits + 8 ÷ block + 32 ÷ (block × 256)
```

## Part 4: train on top

Fill in `QLoRALinear`. The 4-bit weights never change, but the error still passes through them on its way to the layer before:

```
y  = (W + B·A) x
dB = dy · (A x)ᵀ      dA = (Bᵀ dy) · xᵀ      dx = (W + B·A)ᵀ dy
```

## Part 5: does it fit?

Fill in `finetune_gib`. Use it before you rent a GPU.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Put one weight ten times larger than the rest into a matrix. How much worse does its block get with 256 weights per block, and with 16?
- Merge the trained adapter into the original weights instead of the stored ones. Does the error go up?
- Start `A` at zero as well. Why does nothing train?
