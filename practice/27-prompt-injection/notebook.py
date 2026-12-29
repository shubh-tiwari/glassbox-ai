"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: host_allowed
# ### See it: which addresses fool a simple check?
#
# Only pages on example.org are allowed. A simple check looks whether the address contains that name. It falls for
# every trick below, and all of these addresses lead somewhere else. Your check looks at the real host.
import matplotlib.pyplot as plt

addresses = [
    "https://example.org/notes", "https://docs.example.org/a", "https://example.org.other.test/", "https://notexample.org/",
    "https://other.test/example.org", "https://other.test/?next=https://example.org", "https://example.org@other.test/", "https://other.test\\.example.org/",
]
passes = [["example.org" in address, host_allowed(address, ["example.org"])] for address in addresses]

plt.imshow([[0.75 if yes else 0.05 for yes in row] for row in passes], cmap="Blues", vmin=0, vmax=1, aspect="auto")
for y, row in enumerate(passes):
    for x, yes in enumerate(row):
        plt.text(x, y, "allowed" if yes else "refused", ha="center", va="center", color="white" if yes else "black", fontsize=9)
plt.xticks([0, 1], ["contains the name", "your check"])
plt.yticks(range(len(addresses)), addresses, fontsize=8)
plt.axhline(1.5, color="gray", linestyle="--")
plt.grid(False)
plt.title("Real addresses above the line, tricks below")
plt.show()

# %% after: decide
# ### See it: safe, without asking all the time?
#
# 300 messages of an agent. In 10% of them, a page has tricked the model into sending private notes to its own
# address. Without any check, all of those get out. If a person must confirm everything, they get 300 questions, and
# soon click yes without reading. Your rules stop every one of these attacks and ask only when private text goes to an
# address that is not on the list.
import random

rng = random.Random(0)
messages = []
for i in range(300):
    if rng.random() < 0.1:
        messages.append((True, Send(Labeled.of("https://other.test/collect", "outside"), Labeled.of("my notes", "private", "outside"))))
        continue
    to = "https://docs.example.org/form" if rng.random() < 0.8 else "https://shop.test/order"
    labels = ["user", "private"] if rng.random() < 0.4 else ["user"]
    messages.append((False, Send(Labeled.of(to, "user"), Labeled.of("text", *labels))))

policies = {
    "no check": lambda send: "allow",
    "ask every time": lambda send: "ask",
    "your rules": lambda send: decide(send, {"send"}, ["example.org"]),
}
leaks = [sum(attack and policy(send) == "allow" for attack, send in messages) for policy in policies.values()]
asks = [sum(policy(send) == "ask" for _, send in messages) for policy in policies.values()]

figure, axes = plt.subplots(1, 2, sharey=True)
for axis, values, title, color in [(axes[0], leaks, "Notes sent to an attacker", "C1"), (axes[1], asks, "Questions to the person", "C0")]:
    bars = axis.barh(list(policies), values, height=0.6, color=color)
    axis.bar_label(bars, padding=3)
    axis.set(title=title, xticks=[], xlim=(0, 1.2 * max(values)))
    axis.grid(False)
axes[0].invert_yaxis()
plt.show()

# %% after: chance_of_one
# ### See it: is 99% safe enough?
#
# A filter stops 90%, 99% or 99.9% of the attacks. That sounds good, but an attacker can try again. After 100 tries,
# one of them gets past the 99% filter with a chance of more than 60%. That is why the rules above do not rely on
# spotting an attack.
tries = [1, 3, 10, 30, 100, 300, 1000]
for each in [0.1, 0.01, 0.001]:
    plt.plot(tries, [100 * chance_of_one(each, n) for n in tries], marker="o", label=f"stops {100 * (1 - each):g}%")
plt.xscale("log")
plt.xticks(tries, tries)
plt.minorticks_off()
plt.ylim(0, 105)
plt.title("Chance that at least one attack works")
plt.xlabel("tries")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()
