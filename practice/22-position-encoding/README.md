# 22 · Position encoding (RoPE)

Attention compares words, but it does not know where they stand. RoPE fixes that without adding anything to the words: it turns each query and key by an angle that depends on its position.

## Part 1: turn a vector

Fill in `speeds`, `turn` and `score` in `starter.py`. Take the vector two numbers at a time. Each pair is an arrow, and each has its own speed: the first pair turns a full radian per word, the last ones hardly move.

Then look at what the tests check: move both words by the same amount, and the score does not change.

## Part 2: use it with a KV cache

Fill in `KeyCache`. During generation, tokens arrive one at a time, and every new one must be turned by its real position in the text. Starting again from 0 at each step is a classic bug: nothing crashes, and the model writes nonsense.

## Part 3: read further than in training

Fill in `stretch`. Slow pairs never made a full turn in training, so a longer text shows them angles they have never seen. Slow those down, and leave the fast ones alone: they are what tells neighbours apart.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Rewrite `turn` for a whole batch with NumPy, with no loop over pairs.
- Some libraries pair `v[i]` with `v[i + dim/2]` instead of its neighbour. What happens if you load weights made for one layout into code for the other?
- YaRN and Llama 3.1 do not switch at one speed, but blend between "keep" and "slow down". Add that.
