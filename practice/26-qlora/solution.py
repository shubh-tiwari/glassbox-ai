"""QLoRA in parts: NF4 levels, 4-bit storage, squeezed scales, an adapter on frozen weights, and a memory sum.

Reference answer.
"""

from statistics import NormalDist

import numpy as np

#: Where the outermost NF4 level sits among the normal quantiles, from the bitsandbytes library.
OFFSET = 0.9677083


def nf4_levels():
    """The 16 NF4 levels, sorted, from -1 to 1.

    Positive levels: the normal quantiles at the first 8 of 9 evenly spaced points from OFFSET down to 0.5.
    Negative levels: minus the quantiles at the first 7 of 8 such points. Then add 0, and divide by the largest.
    """
    quantile = NormalDist().inv_cdf
    positive = [quantile(p) for p in np.linspace(OFFSET, 0.5, 9)[:-1]]
    negative = [-quantile(p) for p in np.linspace(OFFSET, 0.5, 8)[:-1]]
    levels = np.array(sorted([*negative, 0.0, *positive]))
    return levels / levels.max()


def quantize(weights, block, levels):
    """Store a flat array of weights. Returns (codes, scales).

    The scale of a block is its largest absolute weight. A code is the number of the level nearest to weight / scale.
    The last block may be shorter. A block of zeros has scale 0, and all its codes point at the level 0.
    """
    codes, scales = [], []
    for start in range(0, len(weights), block):
        part = weights[start : start + block]
        scale = np.abs(part).max()
        shares = part / scale if scale > 0 else np.zeros(len(part))
        codes.append(np.abs(shares[:, None] - levels[None, :]).argmin(axis=1))
        scales.append(scale)
    return np.concatenate(codes), np.array(scales)


def dequantize(codes, scales, block, levels):
    """Turn the codes back into weights: level × the scale of its block."""
    return levels[codes] * np.repeat(scales, block)[: len(codes)]


def pack(codes):
    """Two codes per byte, the first in the high half. An odd last code is paired with 0. Returns a uint8 array."""
    codes = np.asarray(codes, dtype=np.uint8)
    if len(codes) % 2:
        codes = np.append(codes, np.uint8(0))
    return (codes[::2] << 4) | codes[1::2]


def unpack(packed, count):
    """The first `count` codes from packed bytes."""
    codes = np.empty(2 * len(packed), dtype=np.uint8)
    codes[::2] = packed >> 4
    codes[1::2] = packed & 15
    return codes[:count]


def squeeze_scales(scales):
    """Store the scales themselves in 8 bits. Returns them as they come back.

    Every group of 256 scales keeps its largest as a 32-bit number. Each scale becomes a whole number
    from 0 to 255: its share of that largest one, times 255, rounded.
    """
    out = np.array(scales, dtype=float)
    for start in range(0, len(out), 256):
        group = out[start : start + 256]
        top = group.max()
        if top > 0:
            out[start : start + 256] = np.round(group / top * 255) / 255 * top
    return out


def bits_per_weight(block, double):
    """Bits for one 4-bit weight, with its share of the scales. `double` means the scales are squeezed."""
    return 4 + (8 / block + 32 / (block * 256) if double else 32 / block)


class QLoRALinear:
    """A layer whose weights are frozen in 4 bits, with a trainable adapter B @ A in full precision."""

    def __init__(self, weights, rank, rng, block=64):
        self.shape = weights.shape
        self.block = block
        self.levels = nf4_levels()
        codes, scales = quantize(weights.ravel(), block, self.levels)
        self.packed, self.scales = pack(codes), squeeze_scales(scales)
        rows, columns = weights.shape
        self.A = rng.normal(size=(rank, columns)) / np.sqrt(columns)
        self.B = np.zeros((rows, rank))  # B · A starts at zero, so training starts from the stored model

    def frozen(self):
        """The stored weights as a matrix, unpacked and turned back into numbers for this pass."""
        codes = unpack(self.packed, self.shape[0] * self.shape[1])
        return dequantize(codes, self.scales, self.block, self.levels).reshape(self.shape)

    def forward(self, x):
        """The answer for one input vector."""
        self.x = x
        return self.frozen() @ x + self.B @ (self.A @ x)

    def backward(self, dy):
        """From the gradient of the loss for the output: (dB, dA, dx). dx goes on to the layer before."""
        dB = np.outer(dy, self.A @ self.x)
        dA = np.outer(self.B.T @ dy, self.x)
        dx = self.frozen().T @ dy + self.A.T @ (self.B.T @ dy)
        return dB, dA, dx


def finetune_gib(quantized, kept, trainable, block, double):
    """GiB to fine-tune, before activations.

    `quantized` weights are stored in 4 bits and `kept` weights in 16. Every trainable number takes 16 bytes:
    itself, its gradient and two running averages for Adam, 4 bytes each. 1 GiB is 2**30 bytes.
    """
    frozen = quantized * bits_per_weight(block, double) / 8 + kept * 2
    return (frozen + trainable * 16) / 2**30
