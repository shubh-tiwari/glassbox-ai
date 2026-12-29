"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: call_tool
# ### See it: how many turns does an agent need?
#
# A task takes five tool calls that work, and one more turn to answer. Your loop turns a failed call into text, so the
# model simply tries again. The better the tools work, the lower the limit can be. With tools that fail half of the
# time, a tight limit ends most of the runs too early.
import random

import matplotlib.pyplot as plt


def finished(fails, limit, runs=300):
    rng = random.Random(0)

    def tool():
        if rng.random() < fails:
            raise ConnectionError("try again")
        return "ok"

    def model(messages):
        worked = sum(m["role"] == "tool" and m["content"] == "ok" for m in messages)
        return {"answer": "done"} if worked == 5 else {"tool": "step", "args": {}}

    return 100 * sum(run_agent(model, {"step": tool}, "Do it", limit)[0] == "done" for _ in range(runs)) / runs


limits = range(4, 21)
for fails in [0.1, 0.3, 0.5]:
    plt.plot(limits, [finished(fails, limit) for limit in limits], marker="o", label=f"{100 * fails:.0f}% of the calls fail")
plt.ylim(0, 105)
plt.title("Runs that reach an answer")
plt.xlabel("max_turns")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: simulate
# ### See it: why does a long run get expensive?
#
# The model reads the whole conversation again in every turn, so without a cache the bill bends upwards: twice the
# turns cost far more than twice as much. With caching, the old part costs a tenth.
setup = {"fixed": 6000, "output_per_turn": 500, "result_per_turn": 3000, "turns": 30, "window": 200_000}

for label, caching in [("no caching", False), ("caching", True)]:
    rows, _ = simulate(**setup, caching=caching)
    plt.plot([row["turn"] for row in rows], [row["cumulative_cost"] / 1000 for row in rows], marker="o", label=label)

plt.ylim(bottom=0)
plt.title("Cost of the run so far")
plt.xlabel("turn")
plt.ylabel("price of 1,000 input tokens = 1")
plt.legend()
plt.show()

# %% after: simulate
# ### See it: what happens when the window is full?
#
# The same agent, for 60 turns. Without compaction the context grows until it no longer fits, and the run ends there.
# With compaction, the history shrinks to a summary each time it reaches 70% of the window, and the run goes on. What
# the summary leaves out is gone, though.
longer = {**setup, "turns": 60, "window": 128_000, "caching": True}

for label, options in [("no compaction", {}), ("compaction at 70%", {"compact_at": 0.7, "summary_tokens": 4000})]:
    rows, failed_at = simulate(**longer, **options)
    plt.plot([row["turn"] for row in rows], [row["input"] / 1000 for row in rows], label=label)
    if failed_at:
        plt.plot(rows[-1]["turn"], rows[-1]["input"] / 1000, "X", color="C0", markersize=10)

plt.axhline(128, color="gray", linestyle="--", linewidth=1)
plt.ylim(0, 165)
plt.title("Tokens the model reads in each turn (dashed: the window)")
plt.xlabel("turn")
plt.ylabel("thousand tokens")
plt.legend(loc="upper left", ncols=2)
plt.show()
