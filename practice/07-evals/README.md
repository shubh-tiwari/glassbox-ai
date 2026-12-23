# 07 · Evals

Model B scored 72% and model A scored 70%. Is B better? Usually you can't tell yet.

## Part 1: how sure is one score?

Fill in `wilson` in `starter.py`. It gives the range of true pass rates that fit the score you saw.

70 passes out of 100 means anywhere from 60% to 78%. Quadrupling the tasks halves the width.

## Part 2: how reliable is the agent?

Fill in `pass_all`. An agent that succeeds 90% of the time succeeds on 4 attempts in a row only 66% of the time, and on 8 in a row 43%. This assumes the attempts are independent.

## Part 3: comparing two models

Fill in `tasks_needed`, `simulate_eval`, `score_gaps` and `wrong_winner_rate`.

Two models with true pass rates of 75% and 70% need about 1,247 tasks **each** to tell apart reliably. In 400 simulated evals of 50 tasks, the worse model ties or wins 34% of the time.

`seeded_random` is written for you. It is the generator the site uses, so your simulation gives exactly the numbers the page shows.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Run both models on the **same** tasks and compare task by task (a paired test). It usually needs fewer tasks.
- Give each task its own difficulty instead of one shared pass rate.
- Add a grader that is wrong 5% of the time and see what it does to the scores.
