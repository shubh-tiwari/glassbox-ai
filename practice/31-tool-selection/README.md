# 31 · Tool selection

An agent is connected to hundreds of tools. Sending every definition with every message is costly, and the model gets lost among look-alikes. Write the code that finds the right few and adds them without spoiling the prompt cache.

## Part 1: find the right few

Fill in `shortlist` in `starter.py`. It gets one score per tool and returns the names of the best `k`. A tool that scores 0 is never loaded: it would only cost tokens.

Then fill in `found_at_k`: of the requests that need a tool, how often is that tool in the shortlist? If it is not there, the model cannot pick it.

## Part 2: from scores to a choice

Fill in `chances`. We assume the model picks by a softmax over the scores, with "no tool" as one more option that has a fixed score:

```
weight of a tool = e^(score ÷ temperature)
chance of a tool = its weight ÷ all weights together
```

Then `chance_of_run`: a run is only right if every step is.

## Part 3: join look-alikes

Fill in `merge`. Three tools that all find documents become one. The new tool stands where the first of them stood, so the list keeps its order.

## Part 4: what a run costs

A provider keeps the start of your prompt for the next message, at a tenth of the price. But only up to the first token that changed. Fill in two functions:

- `cost_in_front`: the definitions stand before the conversation. A different first tool makes everything new.
- `cost_at_end`: a definition is added after the conversation, once, and nothing before it changes.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give `shortlist` real scores: use your search from exercise 06 on the names and descriptions.
- Rewrite a vague description, such as "Searches items.", and measure `found_at_k` before and after.
- Give the model a `find_tools` tool, so it can search again when the shortlist has nothing that fits.
