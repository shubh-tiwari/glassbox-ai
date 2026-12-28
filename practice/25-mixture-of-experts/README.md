# 25 · Mixture of experts

Build the layer that lets a model store many weights and use only a few of them for each token. Then keep its experts equally busy.

The experts are given: each is a function that turns a matrix of tokens into a matrix of answers. You write everything around them.

## Part 1: the router

Fill in `route` in `starter.py`. Score every expert for every token, take the best few, and turn their scores into weights that add up to 1.

## Part 2: limited room

Fill in `room_for` and `admit`. Every expert has a fixed number of places. First come, first served.

```
places = tokens × experts per token ÷ experts × capacity factor, rounded up
```

## Part 3: the layer

Fill in `moe`. Run each expert **once**, on its own tokens only. A loop over tokens gives the same answer, but it would never be fast on a GPU.

## Part 4: keep them busy

Fill in `extra_loss` and `nudge`, the two usual cures for a router that picks favourites.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Admit the tokens with the highest scores first, instead of first come, first served.
- Add noise to the scores while training. What does it do for an expert that is never chosen?
- Add one shared expert that every token uses, as DeepSeek does.
