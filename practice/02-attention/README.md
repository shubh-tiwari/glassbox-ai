# 02 · Attention

Write the one operation every transformer layer is built around, then build a head that does something you chose.

## Part 1: scaled dot-product attention

Fill in `softmax` and `attention` in `starter.py`.

```
scores  = q · kᵀ ÷ √D          how well each query matches each key
weights = softmax(scores)       each row sums to 1
output  = weights · v           a weighted mix of the value vectors
```

With `causal=True`, token `i` may only look at tokens `0..i`. Set the scores it must not see to `-inf` **before** the softmax, so they get a weight of exactly 0.

The tests check your weights against the numbers the visualizer shows, that the mask hides the future, and that changing a later token cannot change an earlier output.

## Part 2: a head you design

A trained head has learned queries and keys. Here you write them by hand.

Fill in `previous_token_head` so that every token attends to the token just before it:

- the **key** of token `j` is a one-hot vector at position `j`
- the **query** of token `i` points at position `i − 1`, multiplied by `strength`

`q[i] · k[j]` is then `strength` when `j = i − 1` and 0 otherwise. A larger strength makes the head sharper. At strength 6 with 6 tokens and `D = 8`, the last token puts 62.5% of its weight on the previous one; at strength 20 it is over 99%.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Add several heads: split `D` into `heads × head_dim`, attend in each, concatenate.
- Write a head that attends to the **first** token, and one that spreads its weight evenly.
- Drop the `÷ √D` and watch the weights saturate as `D` grows.
