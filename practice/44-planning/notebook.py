"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: run
# ### See it: what is a surprise worth?
#
# Errands in a town of 5 x 5 crossings, with more and more closed roads. One agent has no idea and finds out in front
# of the closed road. The other one was told in the morning. Both get everything done. The gap between the lines is
# what the surprises cost: extra steps, and extra plans.
import random

import matplotlib.pyplot as plt

town = {i: {j for j in range(25) if abs(i // 5 - j // 5) + abs(i % 5 - j % 5) == 1} for i in range(25)}
roads = sorted({road(a, b) for a in town for b in town[a]})


def close_some(rng, number):
    while True:
        shut_now = set(rng.sample(roads, number))
        if len(distances(town, 0, shut_now)) == 25:
            return shut_now


numbers = [0, 2, 4, 6, 8, 10]
walks = {"finds out on the way": [], "knows in the morning": []}
for number in numbers:
    rng, totals = random.Random(5), [0, 0]
    for _ in range(40):
        shut_now, stops = close_some(rng, number), rng.sample(range(1, 25), 4)
        totals[0] += run(town, 0, stops, {}, shut_now)["walked"]
        totals[1] += run(town, 0, stops, {}, shut_now, known=shut_now)["walked"]
    for line, total in zip(walks.values(), totals):
        line.append(total / 40)

for label, line in walks.items():
    plt.plot(numbers, line, marker="o", label=label)
plt.ylim(bottom=0)
plt.title("Steps for four errands, mean of 40 days")
plt.xlabel("closed roads, out of 40")
plt.ylabel("steps")
plt.legend(loc="lower right")
plt.show()

# %% after: attempt
# ### See it: why hand back the mistakes?
#
# A model guesses one of 8 solutions, and a check says whether it is right. With your `attempt`, it gets the list of
# all problems so far. A model that reads it never makes the same mistake twice and is done after 8 tries at the
# latest. One that ignores the list keeps falling into the same holes.
def pass_rate(reads_the_list, tries, runs=400):
    rng, passed = random.Random(0), 0
    for _ in range(runs):
        def guess(problems):
            return rng.choice([s for s in range(8) if not (reads_the_list and str(s) in problems)])

        passed += attempt(guess, lambda s: None if s == 3 else str(s), tries)[1]
    return 100 * passed / runs


amounts = range(1, 13)
for label, reads_the_list in [("reads the list of problems", True), ("ignores it", False)]:
    plt.plot(amounts, [pass_rate(reads_the_list, n) for n in amounts], marker="o", label=label)
plt.ylim(0, 105)
plt.title("Work that passes the check")
plt.xlabel("tries allowed")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()

# %% after: chance_without_mistake
# ### See it: why are long tasks so hard?
#
# Every step is right with 98%. That is plenty for a short task, but after 50 steps, only about one run in three has
# no mistake. A check that catches most mistakes changes the picture more than a slightly better model would.
lengths = range(1, 101)
for label, caught in [("no check", 0.0), ("check finds half", 0.5), ("check finds 90%", 0.9)]:
    plt.plot(lengths, [100 * chance_without_mistake(n, 0.98, caught) for n in lengths], label=label)
plt.ylim(0, 105)
plt.title("Runs without a mistake")
plt.xlabel("steps in the task")
plt.ylabel("%")
plt.legend(loc="lower left")
plt.show()
