"""Train a diffusion model on one-dimensional data. Reference answer.

The model is a table: for each (position, time) cell it stores the velocity it predicts there.
Time runs from t = 0 (data) to t = 1 (noise), along x_t = (1 - t) * data + t * noise.
"""

import math

X_MIN, X_MAX, X_CELLS, T_CELLS = -3.5, 3.5, 35, 20


def seeded_random(seed):
    """The site's random generator (mulberry32). Returns a function giving numbers in [0, 1)."""
    state = seed & 0xFFFFFFFF

    def random():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return random


def gaussian(random):
    """One standard-normal number."""
    u = max(random(), 1e-12)
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * random())


def draw_data(random, blobs, sigma):
    """One data point: pick a blob by weight, then add a little spread. blobs is a list of (centre, weight)."""
    u, total = random(), 0.0
    centre = blobs[-1][0]
    for c, weight in blobs:
        total += weight
        if u < total:
            centre = c
            break
    return centre + sigma * gaussian(random)


def cell(x, t):
    """The table cell (row for time, column for position) that covers a point."""
    column = int((x - X_MIN) / (X_MAX - X_MIN) * X_CELLS)
    return min(int(t * T_CELLS), T_CELLS - 1), min(max(column, 0), X_CELLS - 1)


def make_example(random, blobs, sigma):
    """One training example. Returns (x_t, t, target).

    Draw in this order: data, noise (gaussian), t (uniform).
    x_t mixes the two, and the target is the direction from data to noise.
    """
    data = draw_data(random, blobs, sigma)
    noise = gaussian(random)
    t = random()
    return (1 - t) * data + t * noise, t, noise - data


def train(examples, learning_rate, blobs, sigma, seed):
    """Stochastic gradient descent, one example at a time, from an all-zero table. Returns the table.

    For the loss (prediction - target)² / 2 the gradient is prediction - target, and only one cell is involved.
    """
    random = seeded_random(seed)
    table = [[0.0] * X_CELLS for _ in range(T_CELLS)]
    for _ in range(examples):
        x, t, target = make_example(random, blobs, sigma)
        row, column = cell(x, t)
        table[row][column] -= learning_rate * (table[row][column] - target)
    return table


def mean_loss(table, blobs, sigma, count, seed):
    """Average squared error, (prediction - target)², on fresh examples."""
    random = seeded_random(seed)
    total = 0.0
    for _ in range(count):
        x, t, target = make_example(random, blobs, sigma)
        row, column = cell(x, t)
        total += (table[row][column] - target) ** 2
    return total / count


def sample(table, count, steps, seed):
    """Generate: start each point from gaussian noise at t = 1 and take Euler steps down to t = 0.

    Use the velocity from the middle of each step's time interval, t - dt / 2.
    """
    random = seeded_random(seed)
    dt = 1 / steps
    points = []
    for _ in range(count):
        x = gaussian(random)
        for i in range(steps):
            t = 1 - i * dt - dt / 2
            row, column = cell(x, t)
            x -= dt * table[row][column]
        points.append(x)
    return points
