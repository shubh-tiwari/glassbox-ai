# 15 · LLM serving stack

GPUs are only half of a serving system. Write the parts in front of them: what limits traffic, what remembers prompts, what picks a server, and the sum that tells you how many servers to buy.

These are real components in small form, not a simulation. The page on the site simulates the whole stack under load.

## Part 1: limit the traffic

Fill in `TokenBucket.allow` in `starter.py`. It lets short bursts through but holds the average rate. Nearly every API you use has one.

## Part 2: remember prompts

Fill in `block_keys`, `PrefixCache.match` and `PrefixCache.add`. Many prompts start with the same instructions, and a server that still holds their keys and values can skip reading them.

A block can be reused only if **everything before it** is the same too. That is why keys are chained, and why one changed word at the start of a prompt loses the whole cache.

## Part 3: pick a server

Fill in `pick_server`. The server that knows your prompt is the fastest choice, until everyone is sent there. `slack` sets how much busier it may be.

## Part 4: size the fleet

Fill in `gpus_needed`, a sum worth being able to do on paper. With the numbers from the site, caching the instructions halves the fleet from 18 GPUs to 9.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Limit by tokens instead of requests. Why is that fairer for an LLM?
- Give each customer a separate bucket.
- Put the four parts together: send 1,000 made-up prompts through them and measure the cache hit rate for different values of `slack`.
