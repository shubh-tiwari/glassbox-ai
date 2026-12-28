# 37 · Long-context attention

Build the attention patterns that let a model read long texts, and find out what they cost and what they lose.

## Part 1: who sees whom

Fill in `layer_mask` in `starter.py`. One function covers full layers, windows, skipping and shared tokens.

## Part 2: does the fact arrive?

Fill in `stops` and `share_left`. The first follows a fact through the layers, the second shows how thin it gets. Reaching a token is not the same as being remembered.

## Part 3: attention with a small cache

Fill in `attend` and `RollingCache`. Reading token by token, with a cache that forgets, must give exactly the same numbers as the mask.

## Part 4: the bill

Fill in `cache_bytes`, and compare 32 full layers with 8 full ones and 24 windows.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Let `RollingCache` also keep the first 4 tokens for good. Which mask must it match?
- `stops` with 32 layers and a window of 4,096 needs huge masks. Write a formula for plain windows, and check it on small ones.
- Take a small open model, hide a fact in texts of growing length, and find the length where it stops answering.
