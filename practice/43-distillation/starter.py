"""Distillation: soften a teacher, learn from its chances and from true labels, and choose what to do when it is too much.

Fill in every TODO, then run pytest.
Logits are arrays of shape (examples, choices). Labels are choice numbers, or -1 for an example that nobody has labelled.
"""

import numpy as np


def soften(logits, temperature=1.0):
    """Softmax with a temperature, over the last axis. Must work for logits in the thousands."""
    # TODO 1. Divide by the temperature. Subtract the largest value before np.exp.
    raise NotImplementedError("soften")


def kl(p, q):
    """KL(p || q) over the last axis: the sum of p * log(p / q). Where p is 0, the part is 0 as well."""
    # TODO 2. np.where alone still calculates log(0) and warns. Give log a harmless number there instead.
    raise NotImplementedError("kl")


def distill_loss(student, teacher, labels, temperature, truth):
    """The loss of a batch, and its gradient for the student's logits. Returns (loss, gradient).

    loss = truth * A + (1 - truth) * temperature**2 * B
    A: mean of -log(chance of the true label) over the examples that have a label, at temperature 1. 0 if none has one.
    B: mean of KL(teacher || student) over all examples, both softened.
    """
    # TODO 3. The gradient of A is (chances - one-hot label) / number of labelled examples, and 0 without a label.
    # TODO 4. The gradient of B is (student - teacher) / temperature / number of examples, with softened chances.
    raise NotImplementedError("distill_loss")


def train_student(x, teacher, labels, temperature, truth, steps=300, rate=0.5):
    """Train a student with one layer: logits = x @ weights + bias. Start with zeros. Returns (weights, bias)."""
    # TODO 5. Plain gradient descent on distill_loss. The gradient for the weights is x.T @ gradient of the logits.
    raise NotImplementedError("train_student")


def answer_loss(student, teacher, mask):
    """For a language model: the mean KL(teacher || student) over the tokens of the answers, at temperature 1.

    student and teacher have the shape (answers, tokens, vocabulary). mask (answers, tokens) is 1 for tokens of the
    answer and 0 for the question and padding. Every counted token weighs the same.
    """
    # TODO 6.
    raise NotImplementedError("answer_loss")


def best_match(teacher, candidates, direction):
    """Which student fits best? Returns the row number in candidates, an array (students, answers) of chances.

    direction "cover": the least KL(teacher || student), which punishes a student that never does what the teacher does.
    direction "pick": the least KL(student || teacher), which punishes a student that does what the teacher never does.
    """
    # TODO 7.
    raise NotImplementedError("best_match")
