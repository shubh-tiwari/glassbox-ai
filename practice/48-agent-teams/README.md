# 48 · Multi-agent teams

Build what a lead agent needs: cut the job, find out who has to wait, run the workers side by side, and check what comes back.

## Part 1: can it be split at all?

Fill in `longest_chain`. If the chain is nearly as long as the whole job, no team will help.

## Part 2: cut and plan

Fill in `share_out` and `schedule`. Then compare: whole chapters for each worker, or one step for each worker?

## Part 3: what it costs

Fill in `team_tokens` and `best_team`. More workers cost more tokens, and at some point they cost time as well.

## Part 4: run it

Fill in `run_team`, which really runs workers at the same time and survives when one fails, and `review`, which finds gaps, double work and contradictions.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give `run_team` real workers: calls to a language model with a brief each. Send the missing parts of `review` back.
- Let workers save full results to files and report only a summary with the file name.
- Add a time limit for each worker. What should the lead do with a part that never came back?
