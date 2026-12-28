"""Vision-language models: turn a picture into tokens, and put them into the text.

Reference answer.
A picture is an array (height, width) of numbers. A grid of patches or tokens is an array (rows, columns, numbers).
"""

import numpy as np


def patchify(picture, patch):
    """Cut a picture into squares of patch x patch pixels. Returns an array (rows, columns, patch * patch).

    The pixels of a patch are listed row by row. Both sides of the picture can be divided by patch.
    """
    h, w = picture.shape
    cut = picture.reshape(h // patch, patch, w // patch, patch)
    return cut.transpose(0, 2, 1, 3).reshape(h // patch, w // patch, patch * patch)


def fit_projection(patches, numbers):
    """The best linear projection for getting patches back. Returns (mean, rows).

    patches: (samples, pixels). mean: (pixels,). rows: (numbers, pixels), perpendicular and of length 1: the directions
    in which the patches differ most, the most important one first.
    """
    mean = patches.mean(axis=0)
    _, _, rows = np.linalg.svd(patches - mean, full_matrices=False)
    return mean, rows[:numbers]


def embed(grid, mean, rows):
    """Turn every patch of a grid into numbers: how far it goes in each direction. Returns (rows, columns, numbers)."""
    return (grid - mean) @ rows.T


def draw_again(tokens, mean, rows, patch):
    """The picture as well as the tokens allow it: `embed` and `patchify` backwards. Returns an array (height, width)."""
    r, c, _ = tokens.shape
    cut = (tokens @ rows + mean).reshape(r, c, patch, patch)
    return cut.transpose(0, 2, 1, 3).reshape(r * patch, c * patch)


def merge_average(tokens):
    """2 x 2 neighbours become one token, their mean. Returns (rows / 2, columns / 2, numbers)."""
    r, c, n = tokens.shape
    return tokens.reshape(r // 2, 2, c // 2, 2, n).mean(axis=(1, 3))


def merge_stack(tokens):
    """2 x 2 neighbours become one token, four times as wide. Returns (rows / 2, columns / 2, 4 * numbers).

    Order inside a token: top left, top right, bottom left, bottom right.
    """
    r, c, n = tokens.shape
    return tokens.reshape(r // 2, 2, c // 2, 2, n).transpose(0, 2, 1, 3, 4).reshape(r // 2, c // 2, 4 * n)


def cost(side, patch, merge=1, tile=None, overview=False):
    """What a square picture costs. Returns (tokens, pairs).

    tile: None for the whole picture at once, or the side of the tiles in pixels. A picture that is not larger than a
    tile stays whole. overview: add a copy of the whole picture, shrunk to the size of a tile, if there are tiles.
    pairs: in each view, every patch looks at every patch of the view, itself included.
    tokens: merge x merge patches become one.
    """
    views = [side]
    if tile is not None and side > tile:
        views = [tile] * ((side // tile) ** 2 + (1 if overview else 0))
    patches = [(v // patch) ** 2 for v in views]
    return sum(patches) // merge**2, sum(p * p for p in patches)


def splice(ids, vectors, pictures, picture_id):
    """Put the tokens of the pictures into the text. Returns (row of vectors, mask).

    ids: the token numbers of the text. Where a picture belongs, there is one picture_id. vectors: (len(ids), numbers),
    the vector of each token. pictures: a list of arrays (tokens, numbers), in the order in which they appear.
    Each picture_id is replaced by all tokens of its picture. mask is True for tokens that come from a picture: nobody
    asks the model to predict them.
    Raise ValueError if the number of pictures does not match.
    """
    if sum(i == picture_id for i in ids) != len(pictures):
        raise ValueError("every picture needs exactly one place in the text")
    waiting = iter(pictures)
    parts = [next(waiting) if i == picture_id else vectors[t : t + 1] for t, i in enumerate(ids)]
    masks = [np.full(len(part), i == picture_id) for part, i in zip(parts, ids)]
    return np.concatenate(parts), np.concatenate(masks)
