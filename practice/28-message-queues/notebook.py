"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: Queue
# ### See it: how long should a message stay hidden?
#
# The work takes 10 seconds on average, sometimes much longer. If a message comes back before the work is done, a
# second worker starts the same work. A short time to hide means a lot of double work. A long one means that you wait
# longer if a worker really died, which is the orange line.
import random

import matplotlib.pyplot as plt


def started_twice(hide, jobs=400):
    rng, again = random.Random(0), 0
    for _ in range(jobs):
        queue = Queue(hide=hide, max_tries=99)
        queue.send("job", 0)
        queue.take(0)
        again += queue.take(rng.lognormvariate(2, 0.8)) is not None  # just before the first worker is done
    return 100 * again / jobs


hides = [5, 10, 20, 30, 60, 120]
figure, axes = plt.subplots(1, 2)
axes[0].plot(hides, [started_twice(hide) for hide in hides], marker="o")
axes[0].set(title="Work that is started twice", xlabel="seconds hidden", ylabel="%", ylim=(0, None))
axes[1].plot(hides, hides, marker="o", color="C1")
axes[1].set(title="Delay if a worker dies", xlabel="seconds hidden", ylabel="seconds", ylim=(0, None))
plt.show()

# %% after: work
# ### See it: what does an outage do?
#
# Two orders per second, and the card firm is down for two minutes. Your workers try again, with longer and longer
# pauses. With at most 5 tries, many orders give up before the firm is back, and someone has to look after them by
# hand. With 10 tries, all of them get through.
def outage(max_tries, seconds=420):
    rng, queue, firm = random.Random(1), Queue(hide=30, max_tries=max_tries), CardFirm()
    paid, given_up = [], []
    for now in range(seconds):
        firm.up = not 60 <= now < 180
        for i in range(2 if now < 300 else 0):
            queue.send(f"order-{now}-{i}", now)
        for _ in range(10):
            if work(queue, lambda order: firm.charge(order, 10), now, rng) == "nothing":
                break
        paid.append(len(firm.charges))
        given_up.append(len(queue.aside))
    return paid, given_up


figure, axes = plt.subplots(1, 2, sharey=True)
for axis, max_tries in zip(axes, [5, 10]):
    paid, given_up = outage(max_tries)
    axis.axvspan(60, 180, color="gray", alpha=0.2, linewidth=0)
    axis.plot(paid, label="paid")
    axis.plot(given_up, label="set aside")
    axis.set(title=f"at most {max_tries} tries", xlabel="second (gray: firm is down)", ylim=(0, 650))
axes[0].set_ylabel("orders so far")
axes[0].legend(loc="upper left")
plt.show()

# %% after: drain_seconds
# ### See it: how much spare capacity is enough?
#
# 10 orders per second are normal, and for five minutes there are 50. Every order takes a worker one second. With 11
# workers there is hardly anything to spare, and the line takes hours to clear. A few more workers help enormously,
# and after that each one helps less.
teams = [11, 12, 13, 14, 16, 18, 20, 25, 30, 40]
minutes = [drain_seconds(10, 50, 300, team, 1) / 60 for team in teams]
plt.plot(teams, minutes, marker="o")
plt.ylim(bottom=0)
plt.title("Time to clear the line after the burst")
plt.xlabel("workers")
plt.ylabel("minutes")
plt.show()
