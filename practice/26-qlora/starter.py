"""QLoRA in parts: NF4 levels, 4-bit storage, squeezed scales, an adapter on frozen weights, and a memory sum.

Fill in every TODO, then run pytest.
"""

from statistics import NormalDist  # noqa: F401 (you will need it)

import numpy as np

#: Where the outermost NF4 level sits among the normal quantiles, from the bitsandbytes library.
OFFSET = 0.9677083


def nf4_levels():
    """The 16 NF4 levels, sorted, from -1 to 1.

    Positive levels: the normal quantiles at the first 8 of 9 evenly spaced points from OFFSET down to 0.5.
    Negative levels: minus the quantiles at the first 7 of 8 such points. Then add 0, and divide by the largest.
    """
    # TODO 1. NormalDist().inv_cdf(p) gives a quantile, np.linspace(OFFSET, 0.5, 9)[:-1] the points.
    raise NotImplementedError("nf4_levels")


def quantize(weights, block, levels):
    """Store a flat array of weights. Returns (codes, scales).

    The scale of a block is its largest absolute weight. A code is the number of the level nearest to weight / scale.
    The last block may be shorter. A block of zeros has scale 0, and all its codes point at the level 0.
    """
    # TODO 2. Go block by block: scale, then the nearest level for every weight.
    raise NotImplementedError("quantize")


def dequantize(codes, scales, block, levels):
    """Turn the codes back into weights: level × the scale of its block."""
    # TODO 3. np.repeat(scales, block) gives every weight its scale.
    raise NotImplementedError("dequantize")


def pack(codes):
    """Two codes per byte, the first in the high half. An odd last code is paired with 0. Returns a uint8 array."""
    # TODO 4. codes[::2] << 4 moves a code into the high half of a byte.
    raise NotImplementedError("pack")


def unpack(packed, count):
    """The first `count` codes from packed bytes."""
    # TODO 5. The reverse: >> 4 gives the high half, & 15 the low half.
    raise NotImplementedError("unpack")


def squeeze_scales(scales):
    """Store the scales themselves in 8 bits. Returns them as they come back.

    Every group of 256 scales keeps its largest as a 32-bit number. Each scale becomes a whole number
    from 0 to 255: its share of that largest one, times 255, rounded.
    """
    # TODO 6. Do not change the array you were given.
    raise NotImplementedError("squeeze_scales")


def bits_per_weight(block, double):
    """Bits for one 4-bit weight, with its share of the scales. `double` means the scales are squeezed."""
    # TODO 7.
    raise NotImplementedError("bits_per_weight")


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
        # TODO 8. unpack, dequantize, reshape.
        raise NotImplementedError("frozen")

    def forward(self, x):
        """The answer for one input vector."""
        # TODO 9. Frozen part plus adapter. Keep x in self.x: backward needs it.
        raise NotImplementedError("forward")

    def backward(self, dy):
        """From the gradient of the loss for the output: (dB, dA, dx). dx goes on to the layer before."""
        # TODO 10. dB and dA for the adapter. dx also passes through the frozen weights.
        raise NotImplementedError("backward")


def finetune_gib(quantized, kept, trainable, block, double):
    """GiB to fine-tune, before activations.

    `quantized` weights are stored in 4 bits and `kept` weights in 16. Every trainable number takes 16 bytes:
    itself, its gradient and two running averages for Adam, 4 bytes each. 1 GiB is 2**30 bytes.
    """
    # TODO 11.
    raise NotImplementedError("finetune_gib")
