"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: draw_again
# ### See it: what does the model still see?
#
# A small picture, cut into patches of 8 x 8 pixels. Each patch becomes a few numbers, and your `draw_again` shows
# what is left in them. The large shapes come through first. The thin lines, which are like small print, are only
# sharp with many more numbers.
import matplotlib.pyplot as plt

side = 64
y, x = np.mgrid[0:side, 0:side]
drawing = 0.25 + 0.3 * x / side
drawing[(x - 20) ** 2 + (y - 22) ** 2 < 150] = 1.0
drawing[(abs(x - 46) < 10) & (abs(y - 20) < 10)] = 0.0
for line, top in enumerate(range(40, 60, 4)):
    drawing[top, 6:58] = np.where((np.arange(52) * (line + 3) // 4) % 3 > 0, 1.0, drawing[top, 6:58])

patches = patchify(drawing, 8)
figure, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
views = [("original", drawing)]
for numbers in [2, 6, 20]:
    mean, rows = fit_projection(patches.reshape(-1, 64), numbers)
    views.append((f"{numbers} numbers", draw_again(embed(patches, mean, rows), mean, rows, 8)))
for axis, (title, picture) in zip(axes, views):
    axis.imshow(picture, cmap="gray", vmin=0, vmax=1)
    axis.set(title=title, xticks=[], yticks=[])
    axis.grid(False)
plt.show()

# %% after: merge_stack
# ### See it: merge four tokens, but how?
#
# Two patterns of 2 x 2 tokens that are mirror images. Averaging turns both into the same single token, so the model
# can no longer tell them apart. Stacking keeps all four numbers side by side. It makes just as few tokens, only wider
# ones.
rising = np.array([[0.1, 0.9], [0.9, 0.1]])[..., None]
falling = np.array([[0.9, 0.1], [0.1, 0.9]])[..., None]

figure, axes = plt.subplots(2, 3, figsize=(7.2, 3.2), width_ratios=[2, 1, 4])
for row, (name, grid) in enumerate([("A", rising), ("B", falling)]):
    for axis, title, shown in zip(axes[row], [f"4 tokens {name}", "average", "stack"], [grid[..., 0], merge_average(grid)[0], merge_stack(grid)[0]]):
        axis.imshow(shown, cmap="Blues", vmin=0, vmax=1.2)
        for (i, j), value in np.ndenumerate(shown):
            axis.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if value > 0.6 else "black")
        axis.set(title=title, xticks=[], yticks=[])
        axis.grid(False)
plt.show()

# %% after: cost
# ### See it: what does a larger picture cost?
#
# Twice the side means four times the tokens. The work inside the picture grows much faster, since every patch looks
# at every other: 16 times. Tiles cut that. They look only at themselves, so the work grows in step with the tokens.
# The price is that a tile does not see its neighbours, which is what the small overview is for.
sides = [448, 896, 1344, 1792, 2240]
figure, axes = plt.subplots(1, 2)
for label, options in [("whole", {}), ("tiles and overview", {"tile": 448, "overview": True})]:
    bills = [cost(s, 14, 2, **options) for s in sides]
    axes[0].plot(sides, [tokens for tokens, _ in bills], marker="o", label=label)
    axes[1].plot(sides, [pairs / 1e6 for _, pairs in bills], marker="o", label=label)
axes[0].set(title="Tokens in the text", xlabel="side in pixels", ylim=(0, None))
axes[1].set(title="Pairs of patches, in millions", xlabel="side in pixels", ylim=(0, None))
axes[0].legend()
plt.show()
