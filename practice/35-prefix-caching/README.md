# 35 · Prefix caching

Build the part of a model server that notices when a prompt starts like an earlier one. No model is needed: all of the logic is about keys, chains and counting.

## Part 1: keys

Fill in `block_keys` in `starter.py`. A block may only be reused if everything before it is the same, so the key of each block contains the key before it. A salt keeps customers apart.

## Part 2: the store

Fill in `BlockStore`. Three rules make it work:

- a match ends at the first missing block
- a block in use is never dropped
- the end of a chain is dropped before its beginning

The third needs no tree, only the right order when you mark blocks as used.

## Part 3: what it brings

Fill in `tokens_to_read`, `first_token_seconds` and `prompt_price`.

## Part 4: several servers

Fill in `choose_server`: follow the blocks, unless the line is too long.

## Part 5: find the culprit

Fill in `first_difference`. When reuse drops to zero, this is the first tool you need.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Let `choose_server` weigh seconds against seconds: the reading a match saves against the wait it costs.
- Keep dropped blocks in ordinary memory instead. When is loading them back faster than reading the tokens again?
- Write a test for your own prompt code: build the prompts of two requests and check that `first_difference` is late enough.
