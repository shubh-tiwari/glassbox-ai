# 11 · Diffusion training

Train a diffusion model from nothing. The data is one-dimensional: numbers near −1.5 (70% of the time) or near +1.5 (30%). The model is a table with one predicted velocity per (position, time) cell, so you can print all of it.

## Part 1: one training example

Fill in `make_example` in `starter.py`. This is the whole trick of diffusion training:

1. Take a data point and some noise.
2. Pick a random time `t` and mix them: `x_t = (1 − t) × data + t × noise`.
3. Ask the model, given only `x_t` and `t`, to predict `noise − data`.

No step-by-step noising is simulated. Any `t` can be reached in one line.

## Part 2: train

Fill in `train` and `mean_loss`. The gradient is "prediction minus target", and it touches one cell at a time.

The loss starts at about 3.3 and levels off near 1.9. It **cannot** reach 0: many different pairs of data and noise give the same `x_t`, so the best possible prediction is their average. For diffusion models, judge the samples and not only the loss.

## Part 3: generate

Fill in `sample`: start from noise and follow the table to t = 0. After 40,000 examples the points gather around −1.5 and +1.5, in roughly the right proportion, though the model was never told there were two groups.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Raise the learning rate to 0.8. The loss gets worse. Why?
- Replace the table with a small neural network in PyTorch.
- Add a label for each blob and train on it, dropping the label 10% of the time. That is what guidance needs.
