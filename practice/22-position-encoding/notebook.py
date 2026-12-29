"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: turn
# ### See it: every position gets its own pattern
#
# The vector (1, 0, 1, 0, …) after your `turn`, at 100 positions. Each row is a position, each column one number of the
# vector. On the left the pairs turn quickly and tell neighbours apart. On the right they hardly move within 100 words,
# so they carry the rough position in a long text.
import matplotlib.pyplot as plt

size = 32
pattern = [turn([1, 0] * (size // 2), position, speeds(size)) for position in range(100)]

plt.imshow(pattern, cmap="RdBu", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
plt.colorbar(label="value")
plt.grid(False)
plt.xlabel("number in the vector")
plt.ylabel("position")
plt.show()

# %% after: score
# ### See it: how does the score fade with distance?
#
# The same word twice, further and further apart. Right next to each other the score is high. It falls with distance, but
# not smoothly, because the fast pairs keep coming round. A larger base makes all pairs turn more slowly, so far words
# keep more of their score. Change `bases` and run it again.
bases = [100, 10_000, 1_000_000]
size = 64
word = [size**-0.5] * size  # length 1, so the highest score is 1
distances = range(0, 201)

for base in bases:
    plt.plot(distances, [score(word, 0, word, d, speeds(size, base)) for d in distances], label=f"base {base:,}")

plt.axhline(0, color="gray", linewidth=1)
plt.title("Score of a word with itself, some words away")
plt.xlabel("distance")
plt.ylabel("score")
plt.legend()
plt.show()

# %% after: stretch
# ### See it: which angles does a longer text need?
#
# How far each pair has turned at the end of the text. Pairs above the dashed line have made a full turn in training
# and know every angle. Below it, a text four times longer asks for angles the model has never seen. Your `stretch`
# puts exactly those pairs back to where training ended.
trained, factor, size = 2048, 4, 16
known = speeds(size)
pairs = range(1, size // 2 + 1)

plt.semilogy(pairs, [w * trained * factor for w in known], marker="o", label="4 times longer")
plt.semilogy(pairs, [w * trained * factor for w in stretch(known, trained, factor)], marker="o", label="4 times longer, stretched")
plt.semilogy(pairs, [w * trained for w in known], "--", marker="o", label="training")
plt.axhline(2 * math.pi, color="gray", linestyle="--", linewidth=1)
plt.text(1, 2 * math.pi * 0.85, "one full turn", va="top")
plt.xticks(pairs)
plt.title("Angle at the last word")
plt.xlabel("pair")
plt.ylabel("radians")
plt.legend()
plt.show()
