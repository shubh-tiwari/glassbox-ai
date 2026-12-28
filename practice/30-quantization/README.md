# 30 · Quantization

Store a trained layer in a few bits, keep its answers, and work out how much faster it runs. All of it is plain NumPy: this is what GPTQ, llama.cpp and other engines do for every layer.

## Part 1: levels and codes

Fill in `level_grid`, `to_codes` and `from_codes` in `starter.py`. A number is stored as a small whole number, its code:

```
number ≈ step × (code − zero)
```

Weights get the same levels on both sides of 0. Values after ReLU are never negative, so their levels are shifted.

## Part 2: round a matrix

Fill in `quantize_rows`. Every row has its own step, taken from its largest weight.

## Part 3: round for the answers

Fill in `round_for_answers`, the core of GPTQ. Once a weight is rounded, the weights that are still free move to make up for its error:

```
e = before − after
column j  −=  e × P[j, i] ÷ P[i, i]      for every later input j
```

`P` is the inverse of how often inputs are large together. The weights end up further from the original ones, and the answers closer.

## Part 4: values

Fill in `calibrate`, which finds the range of the values from examples, and `whole_number_layer`, which multiplies without a single fraction until the last step.

## Part 5: what does it buy?

Fill in `tokens_per_second`. Reading the weights and calculating with them happen at the same time, and the slower one counts.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give `round_for_answers` examples whose inputs have nothing to do with each other. How much of its lead is left?
- Let `calibrate` ignore the largest 0.1% of the values. When does that help, and when does it hurt?
- Find the batch size from which 4 bits are no faster than 8 on your own machine.
