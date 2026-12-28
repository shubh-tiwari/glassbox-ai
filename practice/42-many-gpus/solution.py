"""Training on many GPUs: split the data, the matrices and the layers, and get exactly the same gradients.

Reference answer.
The "GPUs" are plain lists here. What matters is that each one only uses its own part, and what they must send.
The network has two matrices, w1 (inputs, hidden) and w2 (hidden, outputs):
  prediction = tanh(x @ w1) @ w2, loss = mean over the rows of x of the summed squared errors
"""

import math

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
    total = [np.zeros_like(w1), np.zeros_like(w2)]
    for xs, ys in zip(np.array_split(x, copies), np.array_split(y, copies)):
        for sum_, part in zip(total, gradient(w1, w2, xs, ys)):
            sum_ += part * len(xs) / len(x)
    return tuple(total)


def ring_sum(vectors):
    """Every GPU has a vector, and in the end every GPU has the sum. Each GPU only sends to the next one.

    vectors: n lists with n numbers each, so a chunk is a single number. Returns (the n vectors after the sum, what
    was sent: one list per round with the chunk that each GPU sent).
    Rounds 0 to n - 2 add up: in round r, GPU g sends chunk (g - r) % n, and the receiver adds it to its own.
    Then n - 1 rounds hand the finished chunks round: in round r of these, GPU g sends chunk (g + 1 - r) % n, and the
    receiver replaces its own.
    """
    n = len(vectors)
    now = [list(v) for v in vectors]
    sent = []
    for step in range(2 * (n - 1)):
        adding = step < n - 1
        chunks = [(g - step) % n if adding else (g + 1 - (step - (n - 1))) % n for g in range(n)]
        values = [now[g][c] for g, c in enumerate(chunks)]
        for g, (chunk, value) in enumerate(zip(chunks, values)):
            to = (g + 1) % n
            now[to][chunk] = now[to][chunk] + value if adding else value
        sent.append(chunks)
    return now, sent


def tensor_parallel_gradient(w1, w2, x, y, parts):
    """Each GPU has some columns of w1 and the matching rows of w2, and sees all of x. Returns the full gradients.

    Every GPU can compute its own part of the hidden layer alone. Its part of the prediction is only a summand, so the
    predictions of all GPUs must be added up. After that, every GPU can work out the gradients of its own part alone.
    """
    pairs = list(zip(np.array_split(w1, parts, axis=1), np.array_split(w2, parts, axis=0)))
    hidden = [np.tanh(x @ a) for a, _ in pairs]
    prediction = sum(h @ b for h, (_, b) in zip(hidden, pairs))  # the GPUs talk here
    error = 2 * (prediction - y) / len(x)
    g1 = [x.T @ (error @ b.T * (1 - h**2)) for h, (_, b) in zip(hidden, pairs)]
    g2 = [h.T @ error for h in hidden]
    return np.concatenate(g1, axis=1), np.concatenate(g2, axis=0)


def pipeline_schedule(stages, pieces, forward=1.0, backward=2.0):
    """When does each GPU of a pipeline start each piece? Every GPU has some of the layers.

    Simple version: each GPU does all pieces forward, in order, and after that all pieces backward, in order.
    A piece goes forward on a GPU after it did so on the GPU before, and backward after it did so on the GPU behind.
    The last GPU starts going back as soon as it is done with all pieces forward. Sending takes no time.
    Returns (starts of forward[stage][piece], starts of backward[stage][piece], share of the time that GPUs wait).
    """
    free = [0.0] * stages
    ahead = [[0.0] * pieces for _ in range(stages)]
    back = [[0.0] * pieces for _ in range(stages)]
    for s in range(stages):
        for m in range(pieces):
            arrives = ahead[s - 1][m] + forward if s else 0.0
            ahead[s][m] = max(free[s], arrives)
            free[s] = ahead[s][m] + forward
    for s in reversed(range(stages)):
        for m in range(pieces):
            arrives = back[s + 1][m] + backward if s + 1 < stages else 0.0
            back[s][m] = max(free[s], arrives)
            free[s] = back[s][m] + backward
    work = stages * pieces * (forward + backward)
    return ahead, back, 1 - work / (stages * max(free))


def parameter_bytes(params, copies, matrix, stages, sharding="none"):
    """Bytes that one GPU stores for its parameters: weights (2 bytes each), gradients (2) and optimizer (12).

    The matrices are cut by `matrix` and the layers by `stages`. sharding says what the copies share out evenly among
    themselves: "none", "optimizer" (only the optimizer's numbers) or "all".
    """
    mine = params / (matrix * stages)
    model = 4 / copies if sharding == "all" else 4
    optimizer = 12 if sharding == "none" else 12 / copies
    return mine * (model + optimizer)


def ring_seconds(size, n, rate, delay=0.0):
    """Seconds for a ring sum of `size` bytes over n GPUs. Each sends `rate` bytes a second, and every round starts
    with a `delay`."""
    return 2 * (n - 1) * (size / n / rate + delay)


def save_plan(gpus, save, each=50_000):
    """How often should a run save? All times are in hours. Returns (hours between saves, share of the time lost).

    One GPU runs for `each` hours until it fails, so the first of many fails sooner. A save takes `save` hours.
    Best interval: the square root of 2 * save * (time between failures).
    Lost: the time to save, once per interval, and on average half an interval of work for each failure.
    """
    failure = each / gpus
    interval = math.sqrt(2 * save * failure)
    return interval, save / interval + interval / 2 / failure
