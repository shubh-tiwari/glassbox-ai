"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: simulate
# ### See it: who waits for whom?
#
# Twelve requests on four slots, once with each policy. A row is one request: the thin line is waiting, the bar is
# writing. With static batching the short requests of a batch finish early, but nobody may take their place. Your
# continuous policy fills the gap at once, and all the work is done much earlier.
import random

import matplotlib.pyplot as plt

rng = random.Random(3)
crowd = [{"arrival": 100 * i, "prompt": rng.randint(50, 300), "output": rng.choice([15, 25, 40, 150])} for i in range(12)]

figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 4.4))
for axis, policy in zip(axes, ["static", "continuous"]):
    times = simulate(crowd, 4, policy)
    for row, (one, tokens) in enumerate(zip(crowd, times)):
        axis.plot([one["arrival"], tokens[0]], [row, row], color="gray", linewidth=1)
        axis.barh(row, tokens[-1] - tokens[0], left=tokens[0], height=0.7, color="C0")
    end = max(tokens[-1] for tokens in times)
    axis.axvline(end, color="C1", linestyle="--")
    axis.set_title(f"{policy}: done after {end / 1000:.1f} s")
    axis.set_ylabel("request")
    axis.set_yticks([0, 5, 11])
    axis.invert_yaxis()
    axis.grid(False, axis="y")
axes[1].set_xlabel("milliseconds")
plt.show()

# %% after: simulate
# ### See it: what does one long prompt do to the others?
#
# Three requests are writing when a fourth arrives with a prompt of 6,000 tokens. Read in one piece, it stops everyone
# for more than half a second: the flat part of the line. Read in chunks, the others hardly notice. The price: with
# 256 tokens per step, the long request gets its own first token half a second later. Change `sizes` and run it again.
sizes = [None, 1024, 256]

guests = [{"arrival": 0, "prompt": 50, "output": 80} for _ in range(3)] + [{"arrival": 500, "prompt": 6000, "output": 10}]
for number, size in enumerate(sizes):
    times = simulate(guests, 4, "continuous", size)
    plt.step(times[0], range(1, 81), where="post", label="all at once" if size is None else f"{size} per step")
    plt.plot(times[3][0], 2 + 5 * number, "D", color=f"C{number}", markersize=6)

plt.title("Tokens of a request that was already writing")
plt.xlabel("milliseconds (diamonds: first token of the long request)")
plt.ylabel("tokens")
plt.legend()
plt.show()

# %% after: summarize
# ### See it: how much traffic can it take?
#
# The average wait for a first token as more requests arrive per second, on eight slots. Static batching
# makes people wait even when it is quiet, and from about 1.5 requests per second it falls further and further behind.
# Continuous batching takes about twice as much traffic on the same GPU before its queue starts to grow.
def traffic(per_second, count=150):
    rng, now, made = random.Random(1), 0.0, []
    for _ in range(count):
        now += rng.expovariate(per_second) * 1000
        made.append({"arrival": now, "prompt": rng.randint(50, 400), "output": rng.choice([10, 30, 60, 200])})
    return made


rates = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]
for policy in ["static", "continuous"]:
    waits = []
    for rate in rates:
        crowd_now = traffic(rate)
        waits.append(summarize(crowd_now, simulate(crowd_now, 8, policy, 256))["mean_first_token"] / 1000)
    plt.plot(rates, waits, marker="o", label=policy)

plt.ylim(bottom=0)
plt.title("Average wait for the first token")
plt.xlabel("requests per second")
plt.ylabel("seconds")
plt.legend()
plt.show()
