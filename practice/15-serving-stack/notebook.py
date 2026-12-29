"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: TokenBucket
# ### See it: what does the size of the bucket change?
#
# Usually 4 requests arrive per second, and for ten seconds there are 20. The limit is 5 a second. A small bucket cuts
# the burst off at once. A large one lets it through until it is empty, and only then holds the line. The rate decides
# what is normal, and the bucket what is still forgiven.
import matplotlib.pyplot as plt

arrivals = [20 if 20 <= second < 30 else 4 for second in range(50)]
plt.step(range(50), arrivals, where="post", color="gray", linestyle="--", linewidth=1, label="arriving")

for burst in [5, 80]:
    bucket, passed = TokenBucket(5, burst), []
    for second, number in enumerate(arrivals):
        passed.append(sum(bucket.allow(second + i / number) for i in range(number)))
    plt.step(range(50), passed, where="post", label=f"passing, bucket of {burst}")

plt.ylim(bottom=0)
plt.title("Requests per second")
plt.xlabel("second")
plt.ylabel("requests")
plt.legend(loc="upper left", fontsize=8)
plt.show()

# %% after: pick_server
# ### See it: how loyal should the balancer be?
#
# Eight servers, and 30 customers who each have their own long instructions. Each server only has room for a few of
# them. With a slack of 0, requests go wherever it is quiet, and many instructions are read again. More slack sends
# them back to the server that knows them. But then the lines get uneven.
import random


def balance(slack, requests=1500):
    rng = random.Random(0)
    servers = [{"cache": PrefixCache(100), "running": 0} for _ in range(8)]
    ends, reused, extra = [], 0, 0
    for now in range(requests):
        for end in [e for e in ends if e[0] <= now]:
            servers[end[1]]["running"] -= 1
            ends.remove(end)
        who = min(29, int(rng.expovariate(0.15)))
        prompt = [who * 1000 + i for i in range(100)]
        i = pick_server(servers, prompt, slack)
        reused += servers[i]["cache"].match(prompt)
        servers[i]["cache"].add(prompt)
        servers[i]["running"] += 1
        ends.append((now + rng.randint(20, 60), i))
        extra += max(s["running"] for s in servers) - sum(s["running"] for s in servers) / 8
    return 100 * reused / (100 * requests), extra / requests


slacks = [0, 1, 2, 3, 4, 6, 8, 12]
results = [balance(slack) for slack in slacks]
figure, axes = plt.subplots(1, 2)
axes[0].plot(slacks, [r[0] for r in results], marker="o")
axes[0].set(title="Tokens found in the cache", xlabel="slack", ylabel="%", ylim=(0, 105))
axes[1].plot(slacks, [r[1] for r in results], marker="o", color="C1")
axes[1].set(title="Extra line at the busiest server", xlabel="slack", ylabel="requests above average", ylim=(0, None))
plt.show()

# %% after: gpus_needed
# ### See it: what makes a fleet smaller?
#
# 50 requests per second, each with 3,000 prompt tokens and 300 tokens of answer. More answers at the same time share
# the fixed cost of a step, which helps a lot at first and then hardly at all. After that, only less work helps: here
# 2,400 of the prompt tokens are the same instructions every time, and come out of the cache.
batches = [1, 2, 4, 8, 16, 32, 64]
for label, read in [("everything is read", 3000), ("instructions cached", 600)]:
    fleet = [gpus_needed(50, read, 300, batch, step_ms=10, read_ms=0.05, write_ms=0.1, headroom=0.2) for batch in batches]
    plt.plot(batches, fleet, marker="o", label=label)
plt.xscale("log")
plt.xticks(batches, batches)
plt.minorticks_off()
plt.ylim(bottom=0)
plt.title("GPUs for 50 requests per second")
plt.xlabel("answers written at the same time on each GPU")
plt.ylabel("GPUs")
plt.legend()
plt.show()
