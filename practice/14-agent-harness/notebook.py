"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: is_repeating
# ### See it: when is it a loop, and when just patience?
#
# Sometimes it is right to do the same thing again, for example to ask whether a build has finished. These healthy
# runs have 40 turns, and each action is repeated with a chance of 10%. A check for two equal actions raises an alarm
# in nearly every run. Every extra repeat makes false alarms rarer, but a model that is really stuck also wastes one
# more turn. In your loop an alarm is only a note to the model, so a false one does little harm.
import random

import matplotlib.pyplot as plt


def false_alarm(times, rng):
    messages, last = [], 0
    for turn in range(40):
        if turn == 0 or rng.random() >= 0.1:
            last = turn
        messages.append({"role": "assistant", "content": {"tool": "work", "args": {"on": last}}})
        if is_repeating(messages, times):
            return True
    return False


dice = random.Random(0)
limits = [2, 3, 4, 5, 6]
bars = plt.bar(limits, [100 * sum(false_alarm(times, dice) for _ in range(300)) / 300 for times in limits], width=0.6)
plt.gca().bar_label(bars, fmt="%.0f%%", padding=3)
plt.ylim(0, 110)
plt.grid(False, axis="x")
plt.title("Healthy runs with a false alarm")
plt.xlabel("equal actions in a row before the alarm")
plt.ylabel("% of the runs")
plt.show()

# %% after: compact
# ### See it: how long does the history get?
#
# Each turn adds a short action and a longer result. Without your `compact`, the history grows for as long as the run
# lasts. With it, the middle is folded into a summary whenever the limit is reached, and the saw starts again. Keeping
# more of the latest messages leaves less to fold, so it happens more often.
def history(limit, keep, turns=60):
    messages, lengths = [{"role": "user", "content": "x" * 1000}], []
    for turn in range(turns):
        messages.append({"role": "assistant", "content": "a" * 200})
        messages.append({"role": "tool", "content": "r" * 1800})
        messages = compact(messages, limit, keep, lambda middle: "s" * 1500)
        lengths.append(sum(len(m["content"]) for m in messages) / 1000)
    return lengths


for label, limit, keep in [("never shortened", 10**9, 6), ("limit 40, keep 6 messages", 40_000, 6), ("limit 40, keep 24 messages", 40_000, 24)]:
    plt.plot(range(1, 61), history(limit, keep), label=label)
plt.axhline(40, color="gray", linestyle="--", linewidth=1)
plt.ylim(bottom=0)
plt.title("Length of the history")
plt.xlabel("turn")
plt.ylabel("thousand characters")
plt.legend()
plt.show()
