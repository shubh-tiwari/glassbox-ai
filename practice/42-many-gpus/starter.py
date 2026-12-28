"""Training on many GPUs: split the data, the matrices and the layers, and get exactly the same gradients.

Fill in every TODO, then run pytest.
The "GPUs" are plain lists here. What matters is that each one only uses its own part, and what they must send.
The network has two matrices, w1 (inputs, hidden) and w2 (hidden, outputs):
  prediction = tanh(x @ w1) @ w2, loss = mean over the rows of x of the summed squared errors
"""

import math  # noqa: F401 (you will need it)

import numpy as np


def gradient(w1, w2, x, y):
    """The gradients of the loss on one GPU. Returns (gradient of w1, gradient of w2). Given."""
    hidden = np.tanh(x @ w1)
    error = 2 * (hidden @ w2 - y) / len(x)
    return x.T @ (error @ w2.T * (1 - hidden**2)), hidden.T @ error


def data_parallel_gradient(w1, w2, x, y, copies):
    """Each copy sees its own rows of x and y. Returns the same gradients as `gradient` on all rows.

    np.array_split cuts the rows, so the parts may differ in size by one.
    """
    # TODO 1. Every copy calls gradient on its part, which gives a mean over its own rows.
    #         A plain mean of these means is wrong if the parts differ in size.
    raise NotImplementedError("data_parallel_gradient")


def ring_sum(vectors):
    """Every GPU has a vector, and in the end every GPU has the sum. Each GPU only sends to the next one.

    vectors: n lists with n numbers each, so a chunk is a single number. Returns (the n vectors after the sum, what
    was sent: one list per round with the chunk that each GPU sent).
    Rounds 0 to n - 2 add up: in round r, GPU g sends chunk (g - r) % n, and the receiver adds it to its own.
    Then n - 1 rounds hand the finished chunks round: in round r of these, GPU g sends chunk (g + 1 - r) % n, and the
    receiver replaces its own.
    """
    # TODO 2. All GPUs send at the same time: read what is sent before you change anything. Do not change the input.
    raise NotImplementedError("ring_sum")


def tensor_parallel_gradient(w1, w2, x, y, parts):
    """Each GPU has some columns of w1 and the matching rows of w2, and sees all of x. Returns the full gradients.

    Every GPU can compute its own part of the hidden layer alone. Its part of the prediction is only a summand, so the
    predictions of all GPUs must be added up. After that, every GPU can work out the gradients of its own part alone.
    """
    # TODO 3. np.array_split(w1, parts, axis=1) and np.array_split(w2, parts, axis=0).
    # TODO 4. The only sum over GPUs is the one of the predictions. Put the parts of the gradients together at the end.
    raise NotImplementedError("tensor_parallel_gradient")


def pipeline_schedule(stages, pieces, forward=1.0, backward=2.0):
    """When does each GPU of a pipeline start each piece? Every GPU has some of the layers.

    Simple version: each GPU does all pieces forward, in order, and after that all pieces backward, in order.
    A piece goes forward on a GPU after it did so on the GPU before, and backward after it did so on the GPU behind.
    The last GPU starts going back as soon as it is done with all pieces forward. Sending takes no time.
    Returns (starts of forward[stage][piece], starts of backward[stage][piece], share of the time that GPUs wait).
    """
    # TODO 5. A start is the later of two times: when the GPU is free, and when the piece arrives.
    # TODO 6. The waiting share is 1 - (time that all GPUs work) / (number of GPUs * time until the last one is done).
    raise NotImplementedError("pipeline_schedule")


def parameter_bytes(params, copies, matrix, stages, sharding="none"):
    """Bytes that one GPU stores for its parameters: weights (2 bytes each), gradients (2) and optimizer (12).

    The matrices are cut by `matrix` and the layers by `stages`. sharding says what the copies share out evenly among
    themselves: "none", "optimizer" (only the optimizer's numbers) or "all".
    """
    # TODO 7.
    raise NotImplementedError("parameter_bytes")


def ring_seconds(size, n, rate, delay=0.0):
    """Seconds for a ring sum of `size` bytes over n GPUs. Each sends `rate` bytes a second, and every round starts
    with a `delay`."""
    # TODO 8. How many rounds are there, and how large is a chunk?
    raise NotImplementedError("ring_seconds")


def save_plan(gpus, save, each=50_000):
    """How often should a run save? All times are in hours. Returns (hours between saves, share of the time lost).

    One GPU runs for `each` hours until it fails, so the first of many fails sooner. A save takes `save` hours.
    Best interval: the square root of 2 * save * (time between failures).
    Lost: the time to save, once per interval, and on average half an interval of work for each failure.
    """
    # TODO 9.
    raise NotImplementedError("save_plan")
