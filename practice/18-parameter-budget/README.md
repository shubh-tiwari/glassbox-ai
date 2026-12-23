# 18 · Parameter budget

"8B" means eight billion weights. This exercise finds every one of them, starting from a dozen numbers in a config file.

The tests compare your count with five released models, down to the last weight. If you forget one norm, they fail.

## Part 1: list every tensor

Fill in `tensor_shapes` in `starter.py`. A model file is a list of named tensors, so build that list: embedding table, attention, feed-forward layers, norms, output.

## Part 2: count and group

Fill in `count` and `by_part`. In most models the feed-forward layers hold well over half of all weights.

## Part 3: experts

Fill in `used_per_token`. Mixtral 8x7B has 47 billion weights but uses only 13 billion for each token.

## Part 4: spend a budget

Fill in `widest_model`. Doubling the layers doubles their weights. Doubling the width makes four times as many.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Open a real `config.json` on Hugging Face and count another model. Does your total match?
- Add biases or a plain two-matrix feed-forward layer, and count an older model such as GPT-2.
- Multiply by the bytes per weight to get the size of the download at 16, 8 and 4 bits.

Shapes and sizes come from the models' public config and weight files. `expected.json` also checks the site's own maths.
