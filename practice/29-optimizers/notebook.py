"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: adamw_step
# ### See it: three ways down
#
# A long, narrow valley: steep up and down, almost flat along. Plain steps jump from wall to wall and get along slowly.
# Momentum adds up the small steps that all point the same way. Adam scales each direction by itself, so at first the flat
# one moves as fast as the steep one. It gets to the cross, the lowest point, first, overshoots, and turns back: near the
# end a smaller rate would help. That is what a schedule is for. Change `rates` and run it again.
import matplotlib.pyplot as plt

rates = {"plain": 0.1, "momentum": 0.01, "AdamW": 0.15}
steepness = np.array([0.45, 18.0])
across, up = np.meshgrid(np.linspace(-3, 1.2, 120), np.linspace(-1.2, 1.2, 80))

figure, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 6))
for axis, (name, rate) in zip(axes, rates.items()):
    w, m, v = np.array([-2.6, 1.0]), np.zeros(2), np.zeros(2)
    path = [w]
    for t in range(1, 41):
        g = steepness * w
        if name == "plain":
            w = w - rate * g
        elif name == "momentum":
            w, m = momentum_step(w, g, m, rate)
        else:
            w, m, v = adamw_step(w, g, m, v, t, rate)
        path.append(w)
    axis.contour(across, up, steepness[0] * across**2 / 2 + steepness[1] * up**2 / 2, levels=[0.05, 0.3, 1, 2.5, 5, 9], colors="gray", linewidths=0.6)
    axis.plot(*np.array(path).T, marker="o", markersize=3, linewidth=1.2)
    axis.plot(0, 0, "x", color="C1", markersize=9, markeredgewidth=2)
    axis.set_title(f"{name}: 40 steps, loss {np.sum(steepness * w**2) / 2:.4f}")
    axis.set_ylim(-1.2, 1.2)
    axis.grid(False)
plt.show()

# %% after: learning_rate
# ### See it: the schedule
#
# A short climb, then a long way down. The start is careful because Adam's averages know only a few gradients yet. The
# end is slow so that the weights settle.
for warmup in [20, 100, 300]:
    plt.plot(range(1, 1001), [learning_rate(step, 1000, warmup, 3e-4) for step in range(1, 1001)], label=f"warm-up {warmup}")

plt.title("Learning rate of a run with 1,000 steps")
plt.xlabel("step")
plt.ylabel("rate")
plt.legend()
plt.show()

# %% after: train
# ### See it: what does one bad batch do?
#
# The same training twice. At step 60 one batch gives a gradient 1,000 times too large. Adam's step stays small even
# then, but its average of the squares remembers the shock, so all later steps shrink to almost nothing. With clipping
# the bad batch is just another step.
rng = np.random.default_rng(0)
inputs = rng.normal(size=(200, 10))
target = inputs @ rng.normal(size=10)

for limit, label in [(math.inf, "no limit"), (1.0, "limit 1")]:
    errors = []

    def gradients(weights):
        wrong = inputs @ weights[0] - target
        errors.append(np.mean(wrong**2))
        return [2 * inputs.T @ wrong / len(inputs) * (1000 if len(errors) == 60 else 1)]

    train([np.zeros(10)], gradients, 300, 20, 0.02, limit)
    plt.semilogy(errors, label=label)

plt.axvline(59, color="gray", linestyle="--", linewidth=1)
plt.title("Error while training, with one bad batch at step 60")
plt.xlabel("step")
plt.ylabel("mean squared error")
plt.legend()
plt.show()
