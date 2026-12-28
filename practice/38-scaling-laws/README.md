# 38 · Scaling laws

Before a training run that costs millions, you fit a law to small runs and decide how big the model should be. Write the pieces in NumPy.

## Part 1: the law

Fill in `loss` and `best_split` in `starter.py`. The law gives the loss of n parameters that read d tokens. `best_split` divides a budget of operations between the two.

## Part 2: fit it to small runs

Fill in `fit`. For fixed exponents, the other three numbers follow from least squares; `_solve` is given. So search the two exponents, narrowing the grid each round. The tests fit the same 24 test runs as the page and check what your law predicts for a run a thousand times larger.

## Part 3: limits

Fill in `worth`, which prices text that is read more than once, and `tokens_to_reach`, which turns it around: how long must a model of this size train?

## Part 4: the whole life

Fill in `life_dollars` and `cheapest_size`. With enough traffic, a smaller model trained longer costs less, even though it needs more operations to train.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Fit with only the 12 smallest runs and compare the prediction. How far does the error grow when you extrapolate further?
- Fit the original Chinchilla constants (1.69, 406.4, 0.34, 410.7, 0.28) and compare the best split at 10²⁴ operations. Which one agrees with 20 tokens per parameter?
- Replace least squares with the Huber loss used in the papers, and add one bad run. Which fit moves less?
