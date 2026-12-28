"""Vision-language models: turn a picture into tokens, and put them into the text.

Fill in every TODO, then run pytest.
A picture is an array (height, width) of numbers. A grid of patches or tokens is an array (rows, columns, numbers).
"""

import numpy as np


def patchify(picture, patch):
    """Cut a picture into squares of patch x patch pixels. Returns an array (rows, columns, patch * patch).

    The pixels of a patch are listed row by row. Both sides of the picture can be divided by patch.
    """
    # TODO 1. No loops needed: reshape to (rows, patch, columns, patch), then swap two axes.
    raise NotImplementedError("patchify")


def fit_projection(patches, numbers):
    """The best linear projection for getting patches back. Returns (mean, rows).

    patches: (samples, pixels). mean: (pixels,). rows: (numbers, pixels), perpendicular and of length 1: the directions
    in which the patches differ most, the most important one first.
    """
    # TODO 2. np.linalg.svd of the patches minus their mean, with full_matrices=False.
    raise NotImplementedError("fit_projection")


def embed(grid, mean, rows):
    """Turn every patch of a grid into numbers: how far it goes in each direction. Returns (rows, columns, numbers)."""
    # TODO 3.
    raise NotImplementedError("embed")


def draw_again(tokens, mean, rows, patch):
    """The picture as well as the tokens allow it: `embed` and `patchify` backwards. Returns an array (height, width)."""
    # TODO 4.
    raise NotImplementedError("draw_again")


def merge_average(tokens):
    """2 x 2 neighbours become one token, their mean. Returns (rows / 2, columns / 2, numbers)."""
    # TODO 5.
    raise NotImplementedError("merge_average")


def merge_stack(tokens):
    """2 x 2 neighbours become one token, four times as wide. Returns (rows / 2, columns / 2, 4 * numbers).

    Order inside a token: top left, top right, bottom left, bottom right.
    """
    # TODO 6.
    raise NotImplementedError("merge_stack")


def cost(side, patch, merge=1, tile=None, overview=False):
    """What a square picture costs. Returns (tokens, pairs).

    tile: None for the whole picture at once, or the side of the tiles in pixels. A picture that is not larger than a
    tile stays whole. overview: add a copy of the whole picture, shrunk to the size of a tile, if there are tiles.
    pairs: in each view, every patch looks at every patch of the view, itself included.
    tokens: merge x merge patches become one.
    """
    # TODO 7. List the sides of all views first.
    raise NotImplementedError("cost")


def splice(ids, vectors, pictures, picture_id):
    """Put the tokens of the pictures into the text. Returns (row of vectors, mask).

    ids: the token numbers of the text. Where a picture belongs, there is one picture_id. vectors: (len(ids), numbers),
    the vector of each token. pictures: a list of arrays (tokens, numbers), in the order in which they appear.
    Each picture_id is replaced by all tokens of its picture. mask is True for tokens that come from a picture: nobody
    asks the model to predict them.
    Raise ValueError if the number of pictures does not match.
    """
    # TODO 8.
    raise NotImplementedError("splice")
