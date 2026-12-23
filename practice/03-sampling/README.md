# 03 · Sampling

A model does not output a word. It outputs one score (a **logit**) for every token in its vocabulary. This exercise turns those scores into one chosen token.

`expected.json` holds ten logits for the prompt "The capital of France is", the same ten the visualizer draws.

## Part 1: probabilities

Fill in `softmax` in `starter.py`.

```
p = softmax(logits ÷ temperature)
```

A temperature below 1 sharpens the distribution; above 1 flattens it. Subtract the largest logit before exponentiating, or large logits overflow.

## Part 2: cut the tail

Fill in `top_k` and `top_p`. Both zero out unlikely tokens and renormalize what is left.

- **top-k** keeps a fixed number of tokens.
- **top-p** keeps the smallest set whose probability adds up to `p`, so the number kept depends on how confident the model is.

At temperature 1, top-p 0.9 keeps 4 of the ten tokens here. At temperature 0.5 it keeps 1.

## Part 3: the draw

Fill in `sample`. Given a uniform random number `u` in `[0, 1)`, walk the tokens adding up probability and return the first one whose running total exceeds `u`. This is the only random step in generation.

The tests check your numbers against the visualizer's, and that 20,000 draws land in proportion to the probabilities.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Add greedy decoding (temperature 0) as a special case: return the argmax.
- Add a repetition penalty: divide the logits of tokens already generated.
- Add min-p: keep tokens whose probability is at least `min_p × the top probability`.
