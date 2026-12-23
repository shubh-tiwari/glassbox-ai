# 12 · Continuous batching

A GPU can serve many requests in one step for little more than the cost of one. The scheduler decides who is in the batch. Write its decisions; the main loop, `simulate`, is written for you.

Step times here are simple assumed numbers (20 ms per step, plus a little per token), not a measurement of any GPU. The scheduling is what counts.

## Part 1: who gets a slot

Fill in `admit` in `starter.py`.

- **Static batching** loads a batch, runs it until the last request is done, and only then loads the next.
- **Continuous batching** refills a slot as soon as it is free.

One `if` separates the two. On the mixed requests in the tests, it raises throughput by more than 30%.

## Part 2: long prompts

Fill in `share_reading` and `step_time`. Reading a 6,000-token prompt in one step takes 0.6 seconds, and every other request in the batch waits. Reading it in chunks of 256 tokens lets the others keep writing.

## Part 3: measure it

Fill in `summarize`: tokens per second, the average wait for a first token, and the longest pause between two tokens.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give each request a KV cache size, and admit it only if memory allows.
- Serve the shortest request first. Who gains, and who may wait forever?
- Print the 95th percentile wait instead of the average.
