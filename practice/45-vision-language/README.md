# 45 · Vision-language models

Build the way of a picture into a text model, from pixels to its place between the words.

## Part 1: patches

Fill in `patchify`. It cuts a picture into squares without a single loop.

## Part 2: numbers

Fill in `fit_projection`, `embed` and `draw_again`. One matrix turns every patch into a few numbers. Drawing the picture again shows what got lost.

## Part 3: fewer tokens

Fill in `merge_average` and `merge_stack`. Both leave a quarter of the tokens, but only one keeps the details. Then `cost` counts tokens and pairs, with and without tiles.

## Part 4: into the text

Fill in `splice`. It puts each picture where the text says so.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Load a photo with Pillow, and draw it again with 8, 32 and 128 numbers for each patch.
- Take pictures of handwritten digits, and fit a least squares readout on the tokens. How large may a patch get?
- Add a vector for the row and one for the column to every token. Can a readout now tell where a patch was?
