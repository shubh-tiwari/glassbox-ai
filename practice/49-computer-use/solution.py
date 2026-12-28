"""Computer use: from a point in a picture to a click on the screen, and a loop that checks every action.

Reference answer.
A box is a tuple (x, y, width, height) in pixels, measured from the top left corner.
"""

import math


def to_screen(point, picture, screen):
    """Turn a point (x, y) in a picture into a point on the screen. Returns two floats.

    picture and screen are (width, height). The model names a pixel. Aim at the middle of that pixel, so add 0.5 to
    both numbers before you scale them.
    """
    return tuple((p + 0.5) * s / q for p, q, s in zip(point, picture, screen))


def hit_chance(box, error):
    """The chance that a click aimed at the middle of a box lands inside it.

    In each direction, the click is off by a normally distributed amount with standard deviation `error`, in pixels of
    the screen. Such an amount stays within -a to a with chance erf(a / (error * sqrt(2))).
    """
    return math.prod(math.erf(side / 2 / (error * math.sqrt(2))) for side in box[2:])


def close_up(box, screen, times):
    """The part of the screen to look at again, before clicking something small. Returns a box.

    It is the screen divided by `times` in both directions, with the middle of `box` in its middle. If it would stick
    out of the screen, move it in.
    """
    sizes = [s / times for s in screen]
    corner = [min(max(box[i] + box[i + 2] / 2 - sizes[i] / 2, 0), screen[i] - sizes[i]) for i in (0, 1)]
    return (*corner, *sizes)


def element_at(elements, x, y):
    """What does a click at (x, y) hit? Returns a name, or None.

    elements is a list of (name, box). Later ones lie on top of earlier ones. The left and top edge belong to a box,
    the right and bottom edge do not.
    """
    for name, (left, top, width, height) in reversed(elements):
        if left <= x < left + width and top <= y < top + height:
            return name
    return None


def wait_until_still(picture, sleep, quiet, limit, every=0.1):
    """Wait until the screen has not changed for `quiet` seconds. No model needed. Returns True, or False at the limit.

    picture() returns the screen as it is now, and you can compare two of them with ==. sleep(seconds) waits.
    Take one picture first, then one after each pause of `every` seconds. After a change, the quiet time starts again.
    Give up as soon as you have waited `limit` seconds without success.
    Count the pauses instead of adding up seconds, since 0.1 + 0.2 is not quite 0.3.
    """
    last, still = picture(), 0
    for _ in range(round(limit / every)):
        sleep(every)
        now = picture()
        still = still + 1 if now == last else 0
        last = now
        if still >= round(quiet / every):
            return True
    return False


def run(look, decide, act, tries=3, limit=50):
    """The loop: look, decide, act, and look again. Returns (outcome, list of all actions done).

    look() returns what is on the screen. decide(seen) returns the next action, or None if the task is done.
    act(action) does it. Outcomes:
    "done": decide returned None.
    "stuck": the same action was done `tries` times in a row and is wanted once more, while the screen looked the same
    before each of them. Then something is wrong, and doing it again will not help.
    "limit": `limit` actions were done, and the task is still not finished.
    """
    done, before, same = [], None, 0
    while True:
        seen = look()
        action = decide(seen)
        if action is None:
            return "done", done
        same = same + 1 if (seen, action) == before else 0
        if same >= tries:
            return "stuck", done
        if len(done) >= limit:
            return "limit", done
        before = (seen, action)
        act(action)
        done.append(action)


def picture_tokens_sent(steps, tokens, keep=None):
    """How many picture tokens does a run send in total?

    Each step adds one new picture with `tokens` tokens, and then sends all pictures so far, or only the last `keep`.
    """
    return tokens * sum(n if keep is None else min(n, keep) for n in range(1, steps + 1))
