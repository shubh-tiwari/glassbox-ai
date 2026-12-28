"""Computer use: from a point in a picture to a click on the screen, and a loop that checks every action.

Fill in every TODO, then run pytest.
A box is a tuple (x, y, width, height) in pixels, measured from the top left corner.
"""

import math


def to_screen(point, picture, screen):
    """Turn a point (x, y) in a picture into a point on the screen. Returns two floats.

    picture and screen are (width, height). The model names a pixel. Aim at the middle of that pixel, so add 0.5 to
    both numbers before you scale them.
    """
    # TODO 1.
    raise NotImplementedError("to_screen")


def hit_chance(box, error):
    """The chance that a click aimed at the middle of a box lands inside it.

    In each direction, the click is off by a normally distributed amount with standard deviation `error`, in pixels of
    the screen. Such an amount stays within -a to a with chance erf(a / (error * sqrt(2))).
    """
    # TODO 2. The two directions are independent.
    raise NotImplementedError("hit_chance")


def close_up(box, screen, times):
    """The part of the screen to look at again, before clicking something small. Returns a box.

    It is the screen divided by `times` in both directions, with the middle of `box` in its middle. If it would stick
    out of the screen, move it in.
    """
    # TODO 3.
    raise NotImplementedError("close_up")


def element_at(elements, x, y):
    """What does a click at (x, y) hit? Returns a name, or None.

    elements is a list of (name, box). Later ones lie on top of earlier ones. The left and top edge belong to a box,
    the right and bottom edge do not.
    """
    # TODO 4.
    raise NotImplementedError("element_at")


def wait_until_still(picture, sleep, quiet, limit, every=0.1):
    """Wait until the screen has not changed for `quiet` seconds. No model needed. Returns True, or False at the limit.

    picture() returns the screen as it is now, and you can compare two of them with ==. sleep(seconds) waits.
    Take one picture first, then one after each pause of `every` seconds. After a change, the quiet time starts again.
    Give up as soon as you have waited `limit` seconds without success.
    Count the pauses instead of adding up seconds, since 0.1 + 0.2 is not quite 0.3.
    """
    # TODO 5.
    raise NotImplementedError("wait_until_still")


def run(look, decide, act, tries=3, limit=50):
    """The loop: look, decide, act, and look again. Returns (outcome, list of all actions done).

    look() returns what is on the screen. decide(seen) returns the next action, or None if the task is done.
    act(action) does it. Outcomes:
    "done": decide returned None.
    "stuck": the same action was done `tries` times in a row and is wanted once more, while the screen looked the same
    before each of them. Then something is wrong, and doing it again will not help.
    "limit": `limit` actions were done, and the task is still not finished.
    """
    # TODO 6. Look before every action, and also after the last one.
    raise NotImplementedError("run")


def picture_tokens_sent(steps, tokens, keep=None):
    """How many picture tokens does a run send in total?

    Each step adds one new picture with `tokens` tokens, and then sends all pictures so far, or only the last `keep`.
    """
    # TODO 7.
    raise NotImplementedError("picture_tokens_sent")
