# 50 · A whole language model

The other exercises build one part each. Here you put the parts together: text goes in, and the next word comes out.

The model is tiny, with 13 tokens and two blocks. `build_model` gives you its weights. Nobody trained them. They were set by hand, so that you can explain every guess. It knows three things:

- which word usually follows another: after "cat" comes "sat"
- two short phrases: after "on the" comes "mat"
- what stood in your text before: after "the red dog …", the next "red" is followed by "dog" again

## Part 1: text to vectors

Fill in `encode` and `embed` in `starter.py`. Every word becomes a number, and every number becomes a row of a table. The place in the text is added, since attention cannot see the order of words otherwise.

## Part 2: the parts of a block

Fill in `rms_norm`, `attention` and `mlp`. In attention, tokens read from each other. In the MLP, each token is on its own.

## Part 3: put it together

Fill in `block`, `read_out` and `forward`. Every part adds something to the same path. Nothing is ever replaced.

## Part 4: write

Fill in `generate`. The model only ever guesses one word. A text comes out because each word goes back in.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Teach it a phrase of your own: add it to `PHRASES` and build the model again.
- Replace the highest score by a random choice with a temperature (exercise 03).
- `generate` reads the whole text again for every word. Keep the keys and values instead (exercise 01).
- Swap the two blocks. Why does the model no longer find earlier places?
