"""A small network and its backward pass, in NumPy.

Fill in every TODO, then run pytest.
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
    # TODO 1. For each layer: z = W @ h + b, then the activation (not on the last layer). Keep both lists.
    # TODO 2. (Part 4) If has_skip(net, l), add the layer's input h to its output.
    raise NotImplementedError("forward")


def loss(net, x, y):
    """½ (output − y)² for one example."""
    return 0.5 * (forward(net, x)[0][-1][0] - y) ** 2


def backward(net, values, sums, y):
    """The gradient of the loss for every weight and bias. Returns (weight_grads, bias_grads).

    Both lists have the same shapes as net["weights"] and net["biases"].
    """
    # TODO 3. Start with blame = output - y: how the loss changes with the output.
    # TODO 4. Go through the layers in reverse. error = blame * slope (the output layer has no slope).
    # TODO 5. The weight gradient is np.outer(error, values that came in). What is the bias gradient?
    # TODO 6. The blame for the layer before is W.T @ error. (Part 4) With a skip, the old blame is added.
    raise NotImplementedError("backward")


def nudge(net, x, y, layer, unit, i, by=1e-5):
    """The gradient of one weight without calculus: (loss with +by − loss with −by) / (2 · by).

    Leave the weight as you found it.
    """
    # TODO 7. net["weights"][layer][unit, i] is the weight.
    raise NotImplementedError("nudge")


def train(net, examples, rate, steps):
    """Gradient descent on the mean loss of `examples`, a list of (x, y). Changes net in place.

    Returns the mean loss before every step.
    """
    # TODO 8. In every step, add up the gradients of all examples first. Then move all weights and biases
    #         by -rate * mean gradient. Updating halfway through would mix old and new weights.
    raise NotImplementedError("train")
