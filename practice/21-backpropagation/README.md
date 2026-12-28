# 21 · Backpropagation

Write the backward pass of a small network by hand. No autograd: about twenty lines that every training library runs for you.

The network is the one on the site. Each hidden layer computes `z = W @ h + b`, then `f(z)`. The output is a plain weighted sum, and the loss is `½ (output − target)²`.

## Part 1: forward

Fill in `forward` in `starter.py`. Keep every value on the way: the backward pass needs them again.

## Part 2: backward

Fill in `backward`. Start at the loss and walk the layers in reverse. Two rules are enough:

```
error of a layer  = blame that reaches its output × slope of its activation
gradient of W     = error × values that came in       (an outer product)
```

The blame that reaches the layer before is `W.T @ error`.

## Part 3: check it

Fill in `nudge`. Move one weight up and down a little and see how the loss changes. If that disagrees with your gradient, the gradient is wrong. This check finds almost every mistake in a hand-written backward pass.

## Part 4: a shortcut

Add skip connections. With `skip=True`, a hidden layer after the first puts out `h + f(z)`. Forward needs one more term, and so does backward.

## Part 5: train

Fill in `train`. Average the gradients over the examples, then take one step for all weights at once.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Print the size of the gradient in every layer with 10 sigmoid layers. Then use ReLU, then skips.
- Swap the loss for cross-entropy through a softmax. Which line changes?
- Run many examples at once: `h` becomes a matrix. Which shapes change?
