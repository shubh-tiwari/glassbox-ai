"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: to_picture
# ### See it: how few numbers are enough?
#
# The same three pictures, stored with fewer and fewer numbers. With 4, only the rough place is left. With 40 of 256, you
# can hardly tell. Real models do the same: Stable Diffusion 1.5 keeps 1 number for every 48 in the picture.
import matplotlib.pyplot as plt

library, names = draw_library()
some = [names.index(name) for name in ["large ring top left", "small cross middle right", "large square bottom center"]]
figure, axes = plt.subplots(3, 5, figsize=(7.2, 4.5))
for column, count in enumerate([4, 10, 20, 40, 256]):
    if count < 256:
        short = fit_codec(library, count)
        shown = to_picture(short, to_latent(short, library[some]))
    else:
        shown = library[some]
    axes[0, column].set_title(f"{count} numbers" if count < 256 else "All 256 pixels", fontsize=10)
    for axis, picture in zip(axes[:, column], shown):
        axis.imshow(picture.reshape(SIDE, SIDE), cmap="gray", vmin=0, vmax=1)
        axis.set_axis_off()
plt.show()

# %% after: predict_clean
# ### See it: what the denoiser sees, and what it says
#
# Top: a large ring in less and less noise. Bottom: the best guess of the denoiser, without a prompt. In pure noise it
# can only say "the average of everything". Then it is torn between a few pictures. At half noise, it is sure:
# there are only 72 to choose from.
library, names = draw_library()
codec = fit_codec(library, 40)
latents = to_latent(codec, library)
hidden = latents[names.index("large ring top left")]
noise = np.random.default_rng(1).normal(size=40)
anything = np.full(len(library), 1 / len(library))
times = [1.0, 0.85, 0.75, 0.65, 0.5, 0.2]
figure, axes = plt.subplots(2, len(times), figsize=(7.2, 2.9))
for column, t in enumerate(times):
    noisy = add_noise(hidden, noise, t)
    pair = to_picture(codec, np.array([noisy, predict_clean(noisy, t, latents, anything)]))
    axes[0, column].set_title(f"{t:.0%} noise", fontsize=10)
    for axis, picture in zip(axes[:, column], pair):
        axis.imshow(picture.reshape(SIDE, SIDE), cmap="gray", vmin=0, vmax=1)
        axis.set(xticks=[], yticks=[])
axes[0, 0].set_ylabel("it sees")
axes[1, 0].set_ylabel("it says")
plt.show()

# %% after: generate
# ### See it: from noise to a picture
#
# Three prompts, each on its way from noise to a picture in 20 steps. The first prompt fits only one picture. "ring" fits
# 18, so the noise at the start decides which one you get. With no prompt, it decides everything.
codec = fit_codec(draw_library()[0], 40)
figure, axes = plt.subplots(3, 6, figsize=(7.2, 4))
for row, prompt in zip(axes, ["large ring top left", "ring", ""]):
    path = generate(prompt, seed=5)
    for axis, step in zip(row, [0, 4, 8, 12, 16, 20]):
        axis.imshow(to_picture(codec, path[step][None]).reshape(SIDE, SIDE), cmap="gray", vmin=0, vmax=1)
        axis.set(xticks=[], yticks=[])
    row[0].set_ylabel(prompt or "no prompt", fontsize=8)
for axis, step in zip(axes[0], [0, 4, 8, 12, 16, 20]):
    axis.set_title(f"step {step}", fontsize=10)
plt.show()

# %% after: generate
# ### See it: weak and strong guidance
#
# The prompt "ring", from the same eight starts. At scale 0 the prompt is ignored. At scale 1 all are rings, of both
# sizes. At scale 8 most are large, since those look the least like anything else: out of 100 starts, 87 instead of 55.
# Strong guidance in real models has the same price: closer to the prompt, but with less variety.
codec = fit_codec(draw_library()[0], 40)
figure, axes = plt.subplots(3, 8, figsize=(7.2, 3))
for row, scale in zip(axes, [0, 1, 8]):
    for seed, axis in enumerate(row):
        end = generate("ring", seed=seed, scale=scale)[-1]
        axis.imshow(to_picture(codec, end[None]).reshape(SIDE, SIDE), cmap="gray", vmin=0, vmax=1)
        axis.set(xticks=[], yticks=[])
    row[0].set_ylabel(f"scale {scale}")
plt.show()
