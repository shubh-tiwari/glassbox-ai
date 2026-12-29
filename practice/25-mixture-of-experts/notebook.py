"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: route
# ### See it: who gets which token?
#
# 1,500 tokens, each only two numbers long so that it fits on paper, and a router with four experts. The colour is the
# first choice of your `route`. The router cuts the space into slices, and each expert gets the tokens that point its
# way. On the right, the weight of that first choice out of two: near a border both experts count about the same.
import matplotlib.pyplot as plt

rng = np.random.default_rng(2)
points = rng.normal(size=(1500, 2))
router = np.array([[2.0, 0.3, -1.6, -0.4], [0.4, 1.8, 0.5, -1.9]])
first, odds = route(points, router, 2)

figure, (left, right) = plt.subplots(1, 2, sharey=True)
for number in range(4):
    mine = points[first[:, 0] == number]
    left.plot(*mine.T, "o", markersize=2.5, label=f"expert {number}")
left.legend(markerscale=2.5, loc="upper left", bbox_to_anchor=(-0.02, -0.08), ncols=2)
left.set_title("First choice")
dots = right.scatter(*points.T, c=odds[:, 0], s=5, cmap="Blues_r", vmin=0.5, vmax=1)
right.set_title("Weight of the first choice")
figure.colorbar(dots, ax=right)
for axis in (left, right):
    axis.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    axis.set_xticks([])
    axis.set_yticks([])
plt.show()

# %% after: admit
# ### See it: what happens to the unlucky ones?
#
# A router that likes some experts more than others, and 512 tokens that ask for two experts each. Requests above the
# dashed line are turned away: those tokens lose part of their answer. At the same time other experts have places left,
# which the hardware computes for nothing. Change `factor` and run it again.
factor = 1.25
experts = 8

tokens = np.random.default_rng(0).normal(size=(512, 16))
unfair = np.random.default_rng(1).normal(size=(16, experts)) * np.linspace(3, 0.3, experts)
wanted, _ = route(tokens, unfair, 2)
places = room_for(512, 2, experts, factor)
inside = admit(wanted, experts, places)

got = np.bincount(wanted[inside], minlength=experts)
lost = np.bincount(wanted[~inside], minlength=experts)
plt.bar(range(experts), got, width=0.7, label="admitted")
plt.bar(range(experts), lost, width=0.7, bottom=got, label="turned away")
plt.axhline(places, color="gray", linestyle="--")
plt.text(experts - 0.5, places + 3, f"{places} places", ha="right")
plt.grid(False, axis="x")
plt.xticks(range(experts))
plt.title(f"Requests per expert: {lost.sum() / wanted.size:.0%} turned away")
plt.xlabel("expert")
plt.ylabel("requests")
plt.ylim(0, 250)
plt.legend(ncols=2, loc="upper right")
plt.show()

# %% after: nudge
# ### See it: do the experts even out?
#
# The same unfair router, with your `nudge` after every batch. The bonus rises for idle experts and falls for busy
# ones, until the busiest and the idlest are close to an even share. They never settle completely, because every batch
# is different.
extra, busiest, idlest = np.zeros(experts), [], []
rng = np.random.default_rng(3)

for _ in range(150):
    wanted, _ = route(rng.normal(size=(512, 16)), unfair, 2, extra)
    load = np.bincount(wanted.ravel(), minlength=experts)
    busiest.append(load.max())
    idlest.append(load.min())
    extra = nudge(extra, wanted, 0.05)

plt.plot(busiest, label="busiest expert")
plt.plot(idlest, label="idlest expert")
plt.axhline(512 * 2 / experts, color="gray", linestyle="--", label="even share")
plt.ylim(bottom=0)
plt.title("Requests per batch")
plt.xlabel("batch")
plt.ylabel("requests")
plt.legend()
plt.show()
