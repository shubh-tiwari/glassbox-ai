"""Turn noise into data by following a velocity field: Euler, Heun and guidance. Reference answer.

The "images" are 2D points and the "dataset" is a few round blobs. For such data the perfect
denoiser has a formula, so no network is needed and every error comes from the sampler.
Time runs from t = 1 (pure noise) to t = 0 (data), along x_t = (1 - t) * data + t * noise.
"""

import numpy as np


def velocity(x, t, blobs, sigma):
    """What a perfect denoiser predicts: the average of (noise - data) given where the points are.

    Written for you. x is [n, 2]; blobs is a list of (centre_x, centre_y, weight). Returns [n, 2].
    """
    blobs = np.asarray(blobs, dtype=float)
    a = 1 - t
    variance = max(a * a * sigma * sigma + t * t, 1e-12)
    d = x[:, None, :] - a * blobs[None, :, :2]
    logs = np.log(blobs[:, 2]) - (d**2).sum(axis=-1) / (2 * variance)
    share = np.exp(logs - logs.max(axis=1, keepdims=True))
    share /= share.sum(axis=1, keepdims=True)  # how likely each point came from each blob
    v = (t / variance) * d - (blobs[None, :, :2] + (a * sigma * sigma / variance) * d)
    return (share[:, :, None] * v).sum(axis=1)


def euler(field, x, steps):
    """Go from t = 1 to t = 0 in equal steps. field(x, t) gives the velocity. One evaluation per step."""
    dt = 1 / steps
    for i in range(steps):
        t = 1 - i * dt
        x = x - dt * field(x, t)
    return x


def heun(field, x, steps):
    """Like Euler, but look ahead: average the velocity here with the velocity where Euler would land.

    Two evaluations per step.
    """
    dt = 1 / steps
    for i in range(steps):
        t = 1 - i * dt
        here = field(x, t)
        there = field(x - dt * here, t - dt)
        x = x - dt * (here + there) / 2
    return x


def guided(unconditional, conditional, scale):
    """Classifier-free guidance: a new field, unconditional + scale * (conditional - unconditional)."""

    def field(x, t):
        base = unconditional(x, t)
        return base + scale * (conditional(x, t) - base)

    return field


def landed_share(x, blobs, radius):
    """Share of points that finish within `radius` of any blob centre."""
    centres = np.asarray(blobs, dtype=float)[:, :2]
    distance = np.linalg.norm(x[:, None, :] - centres[None], axis=-1)
    return float((distance.min(axis=1) <= radius).mean())
