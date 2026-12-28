"""A small network and its backward pass, in NumPy.

Reference answer.
`net` is a dict: "weights" (list of matrices, one row per unit), "biases" (list of vectors), "f" (activation name) and "skip".
The last layer is the output: one unit, no activation, no skip.
"""

import numpy as np


def activate(f, z):
    """The activation function."""
    if f == "relu":
        return np.maximum(0, z)
    if f == "tanh":
        return np.tanh(z)
    return 1 / (1 + np.exp(-z))


def slope(f, z):
    """How fast the activation rises at z."""
    if f == "relu":
        return (z > 0).astype(float)
    if f == "tanh":
        return 1 - np.tanh(z) ** 2
    s = activate("sigmoid", z)
    return s * (1 - s)


def has_skip(net, layer):
    """Only hidden layers after the first have one: input and output must be the same size."""
    return net["skip"] and 0 < layer < len(net["weights"]) - 1


def forward(net, x):
    """Run the network. Returns (values, sums).

    values[0] is x, and values[l + 1] is what layer l puts out. sums[l] is its W @ h + b.
    """
    values, sums = [np.asarray(x, dtype=float)], []
    last = len(net["weights"]) - 1
    for l, (W, b) in enumerate(zip(net["weights"], net["biases"])):
        h = values[-1]
        z = W @ h + b
        sums.append(z)
        out = z if l == last else activate(net["f"], z)
        values.append(out + h if has_skip(net, l) else out)
    return values, sums


def loss(net, x, y):
    """½ (output − y)² for one example."""
    return 0.5 * (forward(net, x)[0][-1][0] - y) ** 2


def backward(net, values, sums, y):
    """The gradient of the loss for every weight and bias. Returns (weight_grads, bias_grads).

    Both lists have the same shapes as net["weights"] and net["biases"].
    """
    layers = len(net["weights"])
    weight_grads, bias_grads = [None] * layers, [None] * layers
    blame = values[-1] - y  # how the loss changes with the output
    for l in reversed(range(layers)):
        error = blame if l == layers - 1 else blame * slope(net["f"], sums[l])
        weight_grads[l] = np.outer(error, values[l])
        bias_grads[l] = error
        through = net["weights"][l].T @ error
        blame = through + blame if has_skip(net, l) else through
    return weight_grads, bias_grads


def nudge(net, x, y, layer, unit, i, by=1e-5):
    """The gradient of one weight without calculus: (loss with +by − loss with −by) / (2 · by).

    Leave the weight as you found it.
    """
    W = net["weights"][layer]
    old = W[unit, i]
    W[unit, i] = old + by
    up = loss(net, x, y)
    W[unit, i] = old - by
    down = loss(net, x, y)
    W[unit, i] = old
    return (up - down) / (2 * by)


def train(net, examples, rate, steps):
    """Gradient descent on the mean loss of `examples`, a list of (x, y). Changes net in place.

    Returns the mean loss before every step.
    """
    losses = []
    for _ in range(steps):
        total, grads = 0.0, None
        for x, y in examples:
            values, sums = forward(net, x)
            total += 0.5 * (values[-1][0] - y) ** 2
            weight_grads, bias_grads = backward(net, values, sums, y)
            new = weight_grads + bias_grads
            grads = new if grads is None else [a + b for a, b in zip(grads, new)]
        for p, g in zip(net["weights"] + net["biases"], grads):
            p -= rate * g / len(examples)
        losses.append(total / len(examples))
    return losses
