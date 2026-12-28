"""Distillation: soften a teacher, learn from its chances and from true labels, and choose what to do when it is too much.

Reference answer.
Logits are arrays of shape (examples, choices). Labels are choice numbers, or -1 for an example that nobody has labelled.
"""

import numpy as np


def soften(logits, temperature=1.0):
    """Softmax with a temperature, over the last axis. Must work for logits in the thousands."""
    z = np.asarray(logits, dtype=float) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def kl(p, q):
    """KL(p || q) over the last axis: the sum of p * log(p / q). Where p is 0, the part is 0 as well."""
    p, q = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    used = p > 0
    return np.where(used, p * np.log(np.where(used, p, 1) / np.where(used, q, 1)), 0).sum(axis=-1)


def distill_loss(student, teacher, labels, temperature, truth):
    """The loss of a batch, and its gradient for the student's logits. Returns (loss, gradient).

    loss = truth * A + (1 - truth) * temperature**2 * B
    A: mean of -log(chance of the true label) over the examples that have a label, at temperature 1. 0 if none has one.
    B: mean of KL(teacher || student) over all examples, both softened.
    """
    n = len(student)
    known = np.flatnonzero(labels >= 0)
    gradient = np.zeros_like(student, dtype=float)
    loss = 0.0
    if len(known):
        chances = soften(student[known])
        rows = np.arange(len(known))
        loss += truth * -np.log(chances[rows, labels[known]]).mean()
        chances[rows, labels[known]] -= 1
        gradient[known] += truth * chances / len(known)
    p, q = soften(teacher, temperature), soften(student, temperature)
    loss += (1 - truth) * temperature**2 * kl(p, q).mean()
    gradient += (1 - truth) * temperature * (q - p) / n
    return loss, gradient


def train_student(x, teacher, labels, temperature, truth, steps=300, rate=0.5):
    """Train a student with one layer: logits = x @ weights + bias. Start with zeros. Returns (weights, bias)."""
    weights = np.zeros((x.shape[1], teacher.shape[1]))
    bias = np.zeros(teacher.shape[1])
    for _ in range(steps):
        _, gradient = distill_loss(x @ weights + bias, teacher, labels, temperature, truth)
        weights -= rate * x.T @ gradient
        bias -= rate * gradient.sum(axis=0)
    return weights, bias


def answer_loss(student, teacher, mask):
    """For a language model: the mean KL(teacher || student) over the tokens of the answers, at temperature 1.

    student and teacher have the shape (answers, tokens, vocabulary). mask (answers, tokens) is 1 for tokens of the
    answer and 0 for the question and padding. Every counted token weighs the same.
    """
    per_token = kl(soften(teacher), soften(student))
    return (per_token * mask).sum() / mask.sum()


def best_match(teacher, candidates, direction):
    """Which student fits best? Returns the row number in candidates, an array (students, answers) of chances.

    direction "cover": the least KL(teacher || student), which punishes a student that never does what the teacher does.
    direction "pick": the least KL(student || teacher), which punishes a student that does what the teacher never does.
    """
    cost = kl(teacher, candidates) if direction == "cover" else kl(candidates, teacher)
    return int(np.argmin(cost))
