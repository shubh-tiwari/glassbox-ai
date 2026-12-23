# 09 · LoRA

Fine-tuning changes a model's weights. **LoRA** leaves them frozen and learns the change as the product of two thin matrices, so there is far less to train.

```
W_new = W + (alpha ÷ rank) × B · A        A is [rank, d_in], B is [d_out, rank]
```

## Part 1: how small is it?

Fill in `lora_params` and `lora_for_model` in `starter.py`.

Rank 8 on the query and value projections of a Llama-3-8B shape is 3,407,872 trainable numbers, or 0.04% of the model.

## Part 2: what does low rank lose?

Fill in `factor` and `relative_error`. The best rank-r copy of a matrix keeps its r largest singular values.

`expected.json` has three weight changes. The first is highly structured: rank 2 misses 9% of it. The last has no structure: rank 4, half the size, still misses 71%. LoRA is a bet that the change you need looks like the first.

## Part 3: the layer

Fill in `LoRALinear.forward` and `merged`.

- `B` starts at zero, so a new adapter changes nothing.
- `forward` multiplies by A and then B. It never builds the full matrix.
- `merged` folds the adapter into the weight, so serving costs nothing extra.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Train the adapter: fit `LoRALinear` to a target matrix with gradient descent on A and B only.
- Keep one frozen weight and swap between two adapters per request.
- Start both A and B at zero. Why does training never move?
