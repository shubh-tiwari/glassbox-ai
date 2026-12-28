# 23 · Speculative decoding

A large model spends most of its time reading its own weights from memory, once for every token it writes. Speculative decoding lets a small model guess a few tokens first, and the large model checks them all in one pass.

The surprising part: the text is exactly as good as before. You will write the rule that makes this true.

## Part 1: one guess

Fill in `keep_chance` and `leftover` in `starter.py`. `large` and `draft` are lists of odds, one number per word.

- Keep a guess with chance `large ÷ draft`, but never more than 1.
- After a rejection, draw from what the draft gave too little of: `large − draft`, with everything below 0 set to 0, scaled to add up to 1.

## Part 2: one round

Fill in `speculate`. Guess `k` tokens, check them from left to right, and stop at the first rejection. The large model always adds one token of its own, so a round writes between 1 and k + 1 tokens.

## Part 3: is it worth it?

Fill in `tokens_per_round`, `speedup` and `best_k`. When each guess survives with chance `a`:

```
tokens per round = 1 + a + a² + … + aᵏ
time per round   = k × draft pass + 1 large pass
```

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Always take the most likely token instead of drawing one. What does the rule become?
- Guess without a second model: look for the last two words earlier in the text, and copy what came after them.
- Let `k` grow after a round where everything passed, and shrink after a rejection.
