# 41 · State space models

Build the layer behind models such as Mamba, and find out what a memory of fixed size can hold.

## Part 1: read

Fill in `keep_table` and `read`. This is the whole model: every cell keeps a part and takes in a part. Cells that choose hardly move at tokens that do not matter.

## Part 2: look inside

Fill in `influence`. The state is a weighted sum of all tokens, so you can say exactly how much of each one is left.

## Part 3: read in parallel

Fill in `join` and `read_in_rounds`. This is why these models train quickly. Then fill in `convolve`, which works only if no cell chooses.

## Part 4: test the memory

Fill in `fit_readout` and `answer`. The last tests hide facts in long texts, train your readout on many of them, and check it on new ones.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Measure how many facts 16, 32 and 64 cells can hold. Does twice the cells mean twice the facts?
- Save the state after a long system prompt, and start many chats from it. What would you have to do with a KV cache?
- Let the model learn which tokens matter, instead of telling it. What would you train it on?
