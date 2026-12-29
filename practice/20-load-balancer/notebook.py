"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: pick_two
# ### See it: what if the news is old?
#
# 2,000 requests for 20 servers, so 100 each would be fair. On the left the balancer always knows every load. Taking the
# emptiest is then perfect, and two choices come close. On the right it hears the loads only after every 200 requests.
# Now everyone runs to the server that looked emptiest: half the servers get double, the others nothing. Two choices
# still work.
import random

import matplotlib.pyplot as plt


def spread(pick, news_every):
    loads, known = [0] * 20, [0] * 20
    for request in range(2000):
        if request % news_every == 0:
            known = list(loads)
        loads[pick(known)] += 1
    return sorted(loads, reverse=True)


everyone, rng = list(range(20)), random.Random(0)
ways = {
    "random": lambda loads: rng.choice(everyone),
    "two choices": lambda loads: pick_two(loads, everyone, rng),
    "emptiest": lambda loads: pick_least(loads, everyone),
}

figure, axes = plt.subplots(1, 2, sharey=True)
for axis, news_every in zip(axes, [1, 200]):
    for label, pick in ways.items():
        axis.plot(range(1, 21), spread(pick, news_every), marker="o", markersize=4, label=label)
    axis.set(title="Fresh news" if news_every == 1 else "News after every 200 requests", xlabel="servers, fullest first", xticks=[1, 5, 10, 15, 20])
axes[0].set_ylabel("requests")
axes[0].set_ylim(bottom=0)
axes[1].legend()
plt.show()

# %% after: call
# ### See it: how do retries make a bad day worse?
#
# What your `call` sends for every request that comes in, when a growing part of all attempts fails. Three retries
# without a limit are harmless while little fails. In an outage they send four times the traffic to servers that are
# already down. The budget allows the same retries on a good day, and stops at about a tenth extra.
def traffic_sent(failing, budget, requests=2000):
    rng, sent = random.Random(0), 0

    def send(server):
        nonlocal sent
        sent += 1
        if rng.random() < failing:
            raise ServerError
        return "answer"

    for _ in range(requests):
        try:
            call(send, rng.choice, [0, 1, 2, 3, 4], 3, budget)
        except ServerError:
            pass
    return sent / requests


failing = [i / 20 for i in range(21)]
plt.plot([100 * f for f in failing], [traffic_sent(f, RetryBudget(share=3, reserve=1e9)) for f in failing], label="no limit")
plt.plot([100 * f for f in failing], [traffic_sent(f, RetryBudget()) for f in failing], label="budget of 10%")
plt.ylim(bottom=0)
plt.title("Attempts per request")
plt.xlabel("% of attempts that fail")
plt.ylabel("attempts")
plt.legend()
plt.show()

# %% after: servers_needed
# ### See it: why not keep servers busy all the time?
#
# 100 requests per second, 0.4 seconds of work each, 4 at once per server. Your `servers_needed` says how many servers
# that takes for a target. The line shows how long the unluckiest 1% then wait before their work begins. Requests come in
# bursts, and only free places can absorb them. Close to 100% there are none left.
import heapq


def slow_wait(places, count=20_000):
    rng, now = random.Random(2), 0.0
    free, waits = [0.0] * places, []
    for _ in range(count):
        now += rng.expovariate(100)
        begin = max(now, heapq.heappop(free))
        waits.append(begin - now)
        heapq.heappush(free, begin + rng.expovariate(1 / 0.4))
    return sorted(waits)[int(0.99 * count)]


targets = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
fleet = sorted({servers_needed(100, 0.4, 4, target, 0) for target in targets})
busy = [100 * 100 * 0.4 / (4 * servers) for servers in fleet]
waits = [1000 * slow_wait(4 * servers) for servers in fleet]

plt.plot(busy, waits, marker="o")
for x, y, servers in zip(busy, waits, fleet):
    plt.annotate(f"{servers}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center")
plt.title("Wait of the slowest 1%, by number of servers")
plt.xlabel("% of the time that servers are busy")
plt.ylabel("milliseconds")
plt.show()
