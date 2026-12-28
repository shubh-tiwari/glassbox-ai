# 47 · Splitting prefill and decode

Build a small simulator of a language model server, and find out what a long prompt does to everybody else.

## Part 1: one step

Fill in `step_seconds`, `move_seconds` and `plan_step`. Reading costs calculation, writing costs memory traffic.

## Part 2: one GPU for both

Fill in `feel` and `serve_shared`. Then compare whole prompts with small chunks.

## Part 3: one GPU for each

Fill in `read_and_move` and `serve_split`. The pauses disappear, but the cache has to travel.

## Part 4: judge it

Fill in `in_time`, which counts the requests that people are happy with, and `readers_needed` for the ratio on paper.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Send the cache layer by layer while the prompt is still being read. How much earlier does the first token come?
- Let several GPUs read and write, and find the best ratio for your traffic.
- Add a limit for memory: a new answer may only start if its cache fits.
