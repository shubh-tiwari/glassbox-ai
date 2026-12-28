# 29 · Optimizers and schedules

Write the few lines that sit between a gradient and a trained model. Every training run of a large language model uses something very close to them.

## Part 1: two optimizers

Fill in `momentum_step` and `adamw_step` in `starter.py`. The tests check that Adam does not care how the loss is scaled, and that the decay stays out of its averages. That second point is the W in AdamW.

## Part 2: stay safe

Fill in `clip`. One bad batch can throw away days of training. Limit how long the whole gradient may be, and refuse one that contains a NaN.

## Part 3: the schedule

Fill in `learning_rate`: a straight warm-up, then a cosine down.

## Part 4: train

Fill in `train`, which uses all of it. The last tests train a small model with noisy data and put a NaN in the middle of a run.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Leave one-dimensional arrays (biases and norms) out of the decay, as most training code does.
- Store `m` and `v` in 16 bits. When does training suffer?
- Save and load a checkpoint in the middle of `train`. What must it hold, so that the result is exactly the same?
