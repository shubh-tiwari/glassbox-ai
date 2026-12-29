"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: euler
# ### See it: from noise to data
#
# 60 points on their way from noise to the four blobs (rings). With one step they all land in the middle, where there is
# no data at all. With more steps the paths can bend, and each point finds a blob.
import matplotlib.pyplot as plt

corners = [(-1.6, -1.6, 0.25), (1.6, -1.6, 0.25), (-1.6, 1.6, 0.25), (1.6, 1.6, 0.25)]
start = np.random.default_rng(1).normal(size=(60, 2))


def anywhere(x, t):
    return velocity(x, t, corners, 0.22)


def draw(axis, end, title):
    for x, y, _ in corners:
        axis.add_patch(plt.Circle((x, y), 0.5, fill=False, color="gray"))
    axis.scatter(*end.T, s=14, color="C1", zorder=3)
    axis.set(title=title, xlim=(-2.9, 2.9), ylim=(-2.9, 2.9), aspect="equal")
    axis.set_axis_off()


figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
for axis, steps in zip(axes, [1, 4, 30]):
    path = []

    def watched(x, t):
        path.append(x)
        return anywhere(x, t)

    end = euler(watched, start, steps)
    axis.plot(*np.moveaxis(np.array([*path, end]), 2, 0), color="C0", linewidth=0.7, alpha=0.6)
    draw(axis, end, f"{steps} step{'s' if steps > 1 else ''}")
plt.show()

# %% after: heun
# ### See it: is looking ahead worth it?
#
# How far the points end up from where a very careful run puts them. Heun evaluates the field twice per step, so both are
# compared at the same number of evaluations, which is what costs time in a real model. With only 4, its two steps are too coarse and Euler wins. From 6 on, looking
# ahead pays off more and more. Both scales are logarithmic.
many = np.random.default_rng(0).normal(size=(300, 2))
exact = heun(anywhere, many, 400)
work = [4, 6, 10, 16, 24, 40, 64, 100]


def distance(end):
    return np.sqrt(((end - exact) ** 2).sum(axis=1).mean())


plt.loglog(work, [distance(euler(anywhere, many, n)) for n in work], marker="o", label="Euler")
plt.loglog(work, [distance(heun(anywhere, many, n // 2)) for n in work], marker="o", label="Heun")
plt.xticks(work, work)
plt.minorticks_off()
plt.title("Average distance from the exact result")
plt.xlabel("evaluations of the field")
plt.ylabel("distance")
plt.legend()
plt.show()

# %% after: guided
# ### See it: how hard should the prompt pull?
#
# The prompt asks for the blob at the lower left. Scale 0 ignores it, 1 follows it. A larger scale pushes past the
# target, which in images shows as harsh, oversaturated pictures. Change `scales` and run it again.
scales = [0, 1, 4]


def prompted(x, t):
    return velocity(x, t, [(-1.6, -1.6, 1)], 0.22)


figure, axes = plt.subplots(1, len(scales), figsize=(7.2, 2.7))
for axis, scale in zip(axes, scales):
    draw(axis, euler(guided(anywhere, prompted, scale), start, 30), f"scale {scale}")
plt.show()
