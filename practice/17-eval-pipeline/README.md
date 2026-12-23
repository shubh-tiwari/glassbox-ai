# 17 · Eval pipeline

Exercise 07 asked how sure one score is. This one builds what sits around it: the steps that decide, every week, whether a new version reaches your users.

These are real components in small form. The page on the site simulates a year of releases through the same steps.

## Part 1: check the judge

Fill in `judge_agreement` and `corrected_rate` in `starter.py`. A judge that calls everything good agrees with people 90% of the time when 90% of answers are good. Kappa shows that it has no skill at all.

## Part 2: compare and decide

Fill in `paired_z` and `gate`. Both versions answer the same tasks, so only the tasks where they differ matter. Some tasks must never fail, whatever the average says.

## Part 3: release to a few, then watch

Fill in `in_canary` and `Monitor.add`. A user must not jump between versions, so a hash decides who goes first. The monitor waits for enough answers before it raises an alarm.

## Part 4: learn from failures

Fill in `add_failures`. A test set that never changes stops covering what users really ask.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- The monitor checks after every answer, so over a long time noise will set it off. How often, for a limit of 2? Try a sequential test.
- Report z separately for each kind of task. An average can hide one group that got much worse.
- Keep a second test set that nobody tunes on, and compare the scores over time.
