"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: step_seconds
# ### See it: why does a long prompt hurt others?
#
# The time of one step while 30 answers are being written. Without a prompt it takes some milliseconds, and the text
# flows. If the same step also reads a prompt of 8,000 tokens, everyone waits for a third of a second. Your two ways
# out: cut the prompt into bites, or read it on another GPU.
import matplotlib.pyplot as plt

reads = range(0, 8001, 250)
plt.plot(reads, [1000 * step_seconds(read, 30, 30 * 1000) for read in reads])
plt.plot([0, 256, 8000], [1000 * step_seconds(read, 30, 30 * 1000) for read in [0, 256, 8000]], "o", color="C0")
for read, label in [(256, "a bite of 256"), (8000, "a whole prompt")]:
    plt.annotate(label, (read, 1000 * step_seconds(read, 30, 30 * 1000)), xytext=(26, -7) if read < 8000 else (-100, -4), textcoords="offset points")
plt.ylim(bottom=0)
plt.title("Time of one step")
plt.xlabel("prompt tokens read in this step")
plt.ylabel("milliseconds")
plt.show()

# %% after: serve_split
# ### See it: what do people feel?
#
# The same 60 requests for two GPUs, one point for each request. To the right means waiting for the first token, up
# means a long pause in the middle. Whole prompts give long pauses. Bites keep the pauses short, and the start takes
# longer. With one GPU for reading and one for writing, pauses are short too, and the start depends on the line in
# front of the one that reads.
import random


def crowd(rate, number=60):
    rng, now, made = random.Random(2), 0.0, []
    for _ in range(number):
        now += rng.expovariate(rate)
        made.append({"arrive": now, "prompt": rng.choice([500, 1000, 2000, 8000]), "answer": rng.randint(50, 200)})
    return made


def two_shared(requests, chunk):
    return serve_shared(requests[::2], chunk) + serve_shared(requests[1::2], chunk)


for label, felt in [("whole prompts", two_shared(crowd(4), 0)), ("bites of 256", two_shared(crowd(4), 256)), ("split", serve_split(crowd(4), 100))]:
    plt.scatter([f for f, _ in felt], [1000 * p for _, p in felt], s=28, label=label)
plt.xscale("log")
plt.yscale("log")
plt.title("One point per request")
plt.xlabel("seconds until the first token")
plt.ylabel("longest pause, in ms")
plt.legend()
plt.show()

# %% after: in_time
# ### See it: how much traffic can two GPUs take?
#
# A request is fine if it starts within one second and never pauses for more than 50 ms. The lines show how many
# requests are fine as the traffic grows, always with two GPUs. Whole prompts fail early, because of the pauses. Bites
# and the split are close to each other here. The split pays off with more GPUs, when you can choose how many read and
# how many write.
rates = [1, 2, 4, 6, 8, 10, 12]
for label, serve in [("whole prompts", lambda r: two_shared(r, 0)), ("bites of 256", lambda r: two_shared(r, 256)), ("split", lambda r: serve_split(r, 100))]:
    plt.plot(rates, [100 * in_time(serve(crowd(rate)), 1.0, 0.05) for rate in rates], marker="o", label=label)
plt.ylim(0, 105)
plt.title("Requests within both limits")
plt.xlabel("requests per second")
plt.ylabel("%")
plt.legend()
plt.show()
