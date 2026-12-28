# 39 · GRPO for reasoning

Let a program check a group of answers, compare each one with its group, and teach a small policy to write out the steps that matter.

## Part 1: the checker

Fill in `read_answer` and `reward` in `starter.py`. Be strict. Whatever you let through, training will find.

## Part 2: compare within the group

Fill in `advantages` and `can_teach`. If all answers of a group are right, or all are wrong, nobody learns anything from it.

## Part 3: learn

Fill in `update`. The last tests use it to train the policy from the page: it adds numbers, often forgets a carry in its head, and finds out that writing helps. One test shows what goes wrong if wrong answers pay for their length too.

## Part 4: the real loss

Fill in `grpo_loss`, the version for a language model: PPO's clip and a KL penalty for each token.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Leave out the division by the spread. Which groups now count more, and which less?
- Give a point for every written step instead of a right answer. What does the policy learn?
- The `trl` package has a `GRPOTrainer`. Compare its loss with yours, line by line.
