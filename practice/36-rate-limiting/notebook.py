"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: TokenBucket
# ### See it: what gets through?
#
# Someone sends four requests per second, from second 45 on. All three allow about 60 a minute. The fixed window
# starts a new count at 60 seconds, so twice the limit passes within half a minute. The sliding window lets 60 through
# and then holds until they are a minute old. Your bucket allows a short burst, and after that a steady flow.
import matplotlib.pyplot as plt

gates = {
    "fixed window": FixedWindow(60, 60),
    "sliding window": SlidingWindow(60, 60),
    "token bucket, burst of 20": TokenBucket(1, 20),
}
moments = [45 + i / 4 for i in range(4 * 115)]

for label, gate in gates.items():
    passed, counts = 0, []
    for now in moments:
        passed += gate.ask(now)[0]
        counts.append(passed)
    plt.plot(moments, counts, label=label)

for border in (60, 120):
    plt.axvline(border, color="gray", linestyle="--", linewidth=1)
plt.ylim(bottom=0)
plt.title("Requests let through so far")
plt.xlabel("second (dashed: a new fixed window begins)")
plt.ylabel("requests")
plt.legend()
plt.show()

# %% after: Budget
# ### See it: why give tokens back?
#
# A user may spend 1,000 tokens a second, and 20,000 at once. Every call may write up to 4,000 tokens, but the usual
# answer has 400. Your `begin` has to reserve the 4,000. With `finish` the unused rest comes back after the answer,
# and the user can make several times more calls.
def calls_made(give_back):
    budget, now, made = Budget(1000, 20_000), 0.0, []
    while now < 60:
        ok, wait = budget.begin("ana", now, 500, 4000)
        if not ok:
            now += wait
            continue
        now += 0.5  # the time the answer takes
        if give_back:
            budget.finish("ana", now, 4000, 400)
        made.append(now)
    return made


for label, give_back in [("the rest comes back", True), ("everything reserved is gone", False)]:
    made = calls_made(give_back)
    plt.step(made, range(1, len(made) + 1), where="post", label=label)

plt.xlim(0, 60)
plt.ylim(bottom=0)
plt.title("Calls finished so far")
plt.xlabel("second")
plt.ylabel("calls")
plt.legend()
plt.show()

# %% after: call
# ### See it: why add a little chance?
#
# 300 clients want in at the same moment, and 100 may pass in every 10 seconds. The others are all told to wait
# equally long. Without a random extra they all come back in the same instant, again and again. With your random extra
# of up to 8 seconds, the same clients arrive spread out.
import heapq

figure, axes = plt.subplots(1, 2, sharey=True)
for axis, spread in zip(axes, [0, 8]):
    gate, chance, tries = FixedWindow(100, 10), random.Random(0).random, []

    # Clients take turns in the order of time. Your `call` asks once, and its second try only tells when it would return.
    line = [(0.0, client) for client in range(300)]
    while line:
        now, client = heapq.heappop(line)
        tries.append(now)
        answers = []

        def send(at):
            answers.append(gate.ask(at) if not answers else (True, 0))
            return answers[-1]

        when, sent = call(send, now, tries=2, spread=spread, chance=chance)
        if sent == 2:
            heapq.heappush(line, (when, client))
    axis.hist(tries, bins=range(0, 31))
    axis.set(title=f"random extra: up to {spread} s" if spread else "no random extra", xlabel="second")
    axis.grid(False, axis="x")
axes[0].set_ylabel("requests per second")
plt.show()
