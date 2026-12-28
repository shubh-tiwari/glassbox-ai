# 42 · Training on many GPUs

Split a small network in three ways, and get exactly the gradients that one GPU would compute.

## Part 1: other data

Fill in `data_parallel_gradient`. Each copy of the model sees some of the rows. Watch out when the rows do not divide evenly.

## Part 2: the ring

Fill in `ring_sum`. Nobody collects everything: each GPU only talks to its neighbour, and in the end all have the sum.

## Part 3: cut the matrices

Fill in `tensor_parallel_gradient`. Each GPU has a part of every matrix. Find out what they must send, and send nothing else.

## Part 4: cut the layers

Fill in `pipeline_schedule` and look at the share of waiting for 1, 4 and 32 pieces.

## Part 5: plan it

Fill in `parameter_bytes`, `ring_seconds` and `save_plan`. They tell you whether a split fits, how long a sum takes, and how often to save.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Let each GPU go backward as soon as a piece returns, instead of doing all pieces forward first. The time stays about the same. What happens to the number of pieces a GPU must remember?
- Combine parts 1 and 3: two copies, each cut over two GPUs.
- Try the real thing with `torch.distributed` and two processes on your own computer. The "gloo" backend needs no GPU.
