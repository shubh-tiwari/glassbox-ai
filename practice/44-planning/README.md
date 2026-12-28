# 44 · Planning and reflection

Build an agent that plans its errands, notices when the world is different from its map, and learns from it.

## Part 1: plan

Fill in `distances` and `best_order`. The plan compares whole routes, not only the next step.

## Part 2: act, and think again

Fill in `run`. The agent follows its plan until something is not as expected. Only then it plans again, for what is left.

## Part 3: check from outside

Fill in `attempt`. It is the loop behind most coding agents: work, run the tests, hand back what went wrong, and stop after a few tries.

## Part 4: remember

Fill in `reflect`, which keeps notes that can go out of date, and `chance_without_mistake`, which shows why checks matter so much in long tasks.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Trying all orders gets slow at about 9 stops. Use dynamic programming over sets of stops, as the page does.
- Write a version of `run` that always goes to the nearest stop. How much further does it walk on average?
- Replace `work` in `attempt` with a real model that writes a function, and `check` with its unit tests.
