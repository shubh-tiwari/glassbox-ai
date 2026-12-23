# 08 · Next-token trainer

Train a language model from nothing. It is tiny: a table with one row per token, holding a score for every possible next token. But the loss, the gradient and the training loop are the ones large models use.

## Part 1: data and loss

Fill in `pair_counts`, `softmax` and `loss` in `starter.py`.

```
loss = average of −ln p(next token | current token)
```

An untrained model gives every token the same probability, so its loss is `ln(vocabulary size)`: here `ln 9 = 2.197`. It is a useful check on real training runs too.

## Part 2: learn

Fill in `gradient` and `train`.

```
gradient of row a = (times a was seen × predicted − actual counts) ÷ pairs
logits            = logits − learning rate × gradient
```

That is "predicted minus actual". One test compares your gradient with a tiny nudge of the loss, which is the standard way to catch a wrong gradient.

## Part 3: know when to stop

Fill in `loss_floor`. The training text is not fully predictable: after "the" come four different words. The floor, 0.665, is the best this kind of model can do on it.

The last test shows **overfitting**. At learning rate 20 the loss on held-out text is lowest after 11 steps. After that the training loss keeps falling while the held-out loss rises.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Train on a longer text of your own and generate from the model.
- Look at two previous tokens instead of one. How fast does the table grow?
- Replace the table with an embedding and a small matrix, then with attention from exercise 02.
