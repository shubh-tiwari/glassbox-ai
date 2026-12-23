# 13 · SFT vs. DPO

A model can answer one prompt in six ways, from "correct, with steps" to "confident and wrong". Tune it two ways, with the real loss functions and exact gradients.

The model is a list of six scores, turned into probabilities by softmax. A real model has billions of parameters behind those scores, but the losses are the same.

## Part 1: supervised fine-tuning (SFT)

Fill in `sft_step` in `starter.py`. You show the model example answers and raise their probability. Given time, it copies the examples exactly, flaws included: 10% of the examples are padded, so 10% of its answers become padded.

## Part 2: direct preference optimization (DPO)

Fill in `dpo_margin` and `dpo_step`. You show pairs, "this one is better than that one". The model widens the gap between the two, compared with a frozen copy of itself, the reference.

Two things to notice in the tests:

- With `margin = 0` the loss is ln 2 = 0.69. Every DPO run starts there.
- For one pair, training stops when the gap has grown by `ln(agreement / (1 − agreement)) / beta`. A larger `beta` keeps the model closer to where it started.

## Part 3: how far did it move?

Fill in `kl`, the usual measure of distance from the starting model.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Set `agreement` to 1. Do the scores ever stop moving?
- Contradict yourself: A over B, B over C, C over A. What does the model learn?
- Write the same two losses in PyTorch and check your gradients with autograd.
