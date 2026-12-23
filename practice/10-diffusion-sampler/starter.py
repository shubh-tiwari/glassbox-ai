"""Turn noise into data by following a velocity field: Euler, Heun and guidance. Fill in every TODO, then run pytest.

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
    # TODO 1. dt = 1 / steps. At step i the time is t = 1 - i · dt.
    # TODO 2. Move against the velocity: x = x - dt · field(x, t). Return x after the last step.
    raise NotImplementedError("euler")


def heun(field, x, steps):
    """Like Euler, but look ahead: average the velocity here with the velocity where Euler would land.

    Two evaluations per step.
    """
    # TODO 3. Take the velocity here, and the velocity where a full Euler step would land, at time t - dt.
    # TODO 4. Step with the average of the two.
    raise NotImplementedError("heun")


def guided(unconditional, conditional, scale):
    """Classifier-free guidance: a new field, unconditional + scale * (conditional - unconditional)."""

    # TODO 5. Define field(x, t): evaluate both fields at (x, t).
    # TODO 6. Combine them with the formula above, and return the function `field`.
    raise NotImplementedError("guided")


def landed_share(x, blobs, radius):
    """Share of points that finish within `radius` of any blob centre."""
    # TODO 7. Distance from every point to every centre; count points whose nearest centre is within radius.
    raise NotImplementedError("landed_share")
