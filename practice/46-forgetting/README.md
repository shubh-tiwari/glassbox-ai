# 46 · Forgetting

Teach a model something new without losing what it knew.

## Part 1: hold on to what matters

Fill in `importance` and `pull`. Together they are elastic weight consolidation (EWC).

## Part 2: learn the new task

Fill in `finetune`. It learns the new task, and can mix in old examples, use the pull, or both.

## Part 3: mix weights

Fill in `mix`. It needs no training at all, and works if the two sets of weights are close to each other.

## Part 4: keep examples and measure

Fill in `keep_sample`, which chooses old examples from data that streams by, and `mean_forgetting`, the usual number to report.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Learn five tasks in a row. Add up the importance of all earlier ones, or keep a running average. Which forgets less?
- Try all shares of `mix` and plot the old score against the new one. When does the curve bend outwards?
- Give `finetune` a small network in PyTorch, and take the slopes from `loss.backward()`, one example at a time.
