"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: close_up
# ### See it: how small can a button be?
#
# The model aims at the middle, but is off by a few pixels. A normal button is easy. A box to tick, with 16 pixels, is
# often missed. If the model first looks at a part of the screen, enlarged 4 times with your `close_up`, the same
# error in the picture is only a quarter as large on the screen.
import matplotlib.pyplot as plt

widths = range(4, 81, 2)
error = 8
_, _, part, _ = close_up((600, 300, 16, 16), (1280, 720), 4)
for label, off in [("whole screen", error), ("enlarged 4 times", error * part / 1280)]:
    plt.plot(widths, [100 * hit_chance((0, 0, w, w), off) for w in widths], label=label)
for w, name in [(16, "box to tick"), (40, "button")]:
    plt.axvline(w, color="gray", linestyle="--", linewidth=1)
    plt.text(w + 1, 3, name, color="gray")
plt.ylim(0, 105)
plt.title("Clicks that hit")
plt.xlabel("width and height of the target, in pixels")
plt.ylabel("%")
plt.legend(loc="center right")
plt.show()

# %% after: wait_until_still
# ### See it: how long should you wait?
#
# Simulated pages that load in several pieces, with pauses in between. If your `wait_until_still` trusts a short
# silence, the next piece still arrives after the click, and the button may have moved. If it waits for a long
# silence, every single action gets slower. The two panels show both sides.
import random


def load_pages(quiet, pages=200):
    rng, early, waited = random.Random(0), 0, 0
    for _ in range(pages):
        changes, at = [], 0
        for _ in range(rng.randint(1, 5)):
            at += rng.expovariate(3)
            changes.append(at)
        clock = [0]

        def pause(_):
            clock[0] += 1

        wait_until_still(lambda: sum(c <= clock[0] / 10 for c in changes), pause, quiet, 20)
        early += changes[-1] > clock[0] / 10
        waited += clock[0] / 10
    return 100 * early / pages, waited / pages


silences = [0.1, 0.2, 0.5, 1, 1.5, 2]
outcomes = [load_pages(quiet) for quiet in silences]
figure, axes = plt.subplots(1, 2)
axes[0].plot(silences, [early for early, _ in outcomes], marker="o")
axes[0].set(title="Page was still loading", xlabel="silence to wait for, in seconds", ylabel="%", ylim=(0, 100))
axes[1].plot(silences, [waited for _, waited in outcomes], marker="o", color="C1")
axes[1].set(title="Waiting before each action", xlabel="silence to wait for, in seconds", ylabel="seconds", ylim=(0, None))
plt.show()

# %% after: picture_tokens_sent
# ### See it: what do old pictures cost?
#
# Every step adds a new picture of the screen, and all of them are sent again each time. After 50 steps that is well
# over a million tokens. If you keep only the last three, the bill grows in a straight line. The model has to write
# down what it still needs from the older ones.
steps = range(1, 51)
for label, keep in [("all pictures", None), ("the last 10", 10), ("the last 3", 3)]:
    plt.plot(steps, [picture_tokens_sent(n, 1200, keep) / 1e6 for n in steps], label=label)
plt.ylim(bottom=0)
plt.title("Picture tokens sent in total")
plt.xlabel("steps")
plt.ylabel("million tokens")
plt.legend()
plt.show()
