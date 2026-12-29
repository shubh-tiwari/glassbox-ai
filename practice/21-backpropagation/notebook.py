"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: backward
# ### See it: does the blame reach the first layer?
#
# Your gradient in a network of 10 hidden layers, layer by layer. The loss is on the right, so read from right to left.
# With sigmoid every layer passes on only a part, and the first layers learn almost nothing. Tanh is steeper and loses
# little here. Skips let the blame go past the layers, so that even sigmoid works. The scale is logarithmic: each line is ten times the one below.
import matplotlib.pyplot as plt


def fresh_net(sizes, f, skip=False, seed=1):
    rng = np.random.default_rng(seed)
    pairs = list(zip(sizes, sizes[1:]))
    return {"weights": [rng.normal(0, a**-0.5, size=(b, a)) for a, b in pairs], "biases": [np.zeros(b) for _, b in pairs], "f": f, "skip": skip}


for name, f, skip in [("sigmoid", "sigmoid", False), ("tanh", "tanh", False), ("sigmoid with skips", "sigmoid", True)]:
    lengths = []
    for seed in range(20):
        deep = fresh_net([16] * 11 + [1], f, skip, seed)
        rng = np.random.default_rng(seed)
        values, sums = forward(deep, rng.normal(size=16))
        weight_grads, _ = backward(deep, values, sums, values[-1][0] - 1)  # the output is always wrong by 1
        lengths.append([np.linalg.norm(g) for g in weight_grads[:-1]])
    plt.semilogy(range(1, 11), np.median(lengths, axis=0), marker="o", label=name)

plt.xticks(range(1, 11))
plt.title("Length of the gradient, middle of 20 random networks")
plt.xlabel("hidden layer")
plt.ylabel("gradient")
plt.legend()
plt.show()

# %% after: nudge
# ### See it: do both ways agree?
#
# On the left every weight of a small network, once with your `backward` and once with your `nudge`. All dots belong on
# the line. On the right, how far they are apart for different sizes of the nudge. Too large, and the curve bends within
# the nudge. Too small, and the computer's rounding takes over.
small = fresh_net([3, 6, 6, 1], "tanh")
x, y = np.array([0.5, -1.0, 0.8]), 1.0
exact = np.concatenate([g.ravel() for g in backward(small, *forward(small, x), y)[0]])


def all_nudged(by):
    return np.array([nudge(small, x, y, l, u, i, by) for l, W in enumerate(small["weights"]) for u, i in np.ndindex(W.shape)])


sizes = 10.0 ** np.arange(-12, 0)
figure, (left, right) = plt.subplots(1, 2)
left.axline((0, 0), slope=1, color="gray", linewidth=1)
left.plot(all_nudged(1e-5), exact, "o", markersize=4)
left.set(title="One dot per weight", xlabel="nudge", ylabel="backward")
right.loglog(sizes, [np.abs(all_nudged(by) - exact).max() for by in sizes], marker="o")
right.set(title="Largest difference", xlabel="size of the nudge")
plt.show()

# %% after: train
# ### See it: what did it learn?
#
# The task: say +1 if both inputs have the same sign, and −1 if not. No straight line can split that. The network only
# sees the four marked points. The colours show what it answers everywhere else.
corners = [([a, b], 1.0 if a * b > 0 else -1.0) for a in (-0.9, 0.9) for b in (-0.9, 0.9)]
learner = fresh_net([2, 8, 8, 1], "tanh", seed=0)
losses = train(learner, corners, 0.1, 300)

grid = np.linspace(-1.5, 1.5, 31)
answers = [[forward(learner, [a, b])[0][-1][0] for a in grid] for b in grid]

figure, (left, right) = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})
left.plot(losses)
left.set(title="Loss while training", xlabel="step", ylabel="loss", ylim=(0, None))
image = right.imshow(answers, origin="lower", extent=(-1.5, 1.5, -1.5, 1.5), cmap="RdBu", vmin=-1.5, vmax=1.5)
for (a, b), want in corners:
    right.text(a, b, "+" if want > 0 else "−", ha="center", va="center", color="black", fontsize=16)
right.set(title="Answer for every input", xlabel="first input", ylabel="second input")
right.grid(False)
figure.colorbar(image, ax=right)
plt.show()
