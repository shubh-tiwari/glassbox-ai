"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: mlp
# ### See it: where the weights are
#
# The share of all weights that each part holds, in your model and in Llama 3 8B. In yours, most sit in the attention.
# In the large one, seven of ten sit in the MLPs: that is where a trained model has room for what it knows.
import matplotlib.pyplot as plt

parts = ["Embedding and places", "Attention", "MLP", "Output"]
tiny = build_model()
yours = [
    tiny["embed"].size + tiny["places"].size,
    sum(w.size for b in tiny["blocks"] for w in b["attention"].values()),
    sum(w.size for b in tiny["blocks"] for w in b["mlp"].values()),
    tiny["output"].size,
]
# 32 layers, vectors of 4,096 numbers, 128,256 tokens, 8 of 32 heads for keys and values, MLP width 14,336
llama = [128_256 * 4096, 32 * 4096 * (2 * 4096 + 2 * 1024), 32 * 3 * 4096 * 14_336, 128_256 * 4096]
figure, axis = plt.subplots(figsize=(7.2, 2.6))
rows = [f"Llama 3 8B\n{sum(llama) / 1e9:.1f} billion", f"Yours\n{sum(yours):,}"]
left = np.zeros(2)
for i, part in enumerate(parts):
    share = np.array([llama[i] / sum(llama), yours[i] / sum(yours)])
    axis.barh(rows, share, left=left, label=part, height=0.55)
    for y, (start, width) in enumerate(zip(left, share)):
        if width > 0.05 and i < 3:
            axis.text(start + width / 2, y, f"{width:.0%}", ha="center", va="center", color="white" if i < 2 else "black")
    left = left + share
axis.set(xlim=(0, 1), xticks=[])
axis.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.45, 0), fontsize=8, frameon=False)
plt.show()

# %% after: block
# ### See it: who reads from whom
#
# Each row is a token that reads, and each column a token it reads from. In block 1, every token looks at the one before
# it. Block 2 can build on that: the last "red" looks for a token that came after an earlier "red", and finds "dog".
model = build_model()
words = "the red dog ran to the red".split()
x = embed(model, encode(" ".join(words)))
figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
for number, (axis, w) in enumerate(zip(axes, model["blocks"]), 1):
    seen = attention(rms_norm(x), w["attention"])[0]
    axis.imshow(seen, cmap="Blues", vmin=0, vmax=1.15)
    for r, c in np.argwhere(seen > 0.25):
        axis.text(c, r, f"{seen[r, c]:.0%}", ha="center", va="center", fontsize=7, color="white" if seen[r, c] > 0.6 else "black")
    axis.grid(False)
    axis.set_title(f"Block {number}")
    axis.set_xticks(range(len(x)), ["<s>", *words], rotation=45)
    axis.set_yticks(range(len(x)), ["<s>", *words])
    x = block(x, w)
axes[0].set_ylabel("the token that reads")
plt.show()

# %% after: forward
# ### See it: the guess changes on the way up
#
# What the model would say if it had to stop early. After the embedding it knows nothing. Block 1 sees "the" and says
# "cat", the usual next word. Block 2 also sees the "on" before it, and changes the guess to "mat".
model = build_model()
_, stages = forward(model, encode("the cat sat on the"))
figure, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), sharey=True)
for axis, state, title in zip(axes, stages, ["After the embedding", "After block 1", "After block 2"]):
    chance = softmax(read_out(model, state)[-1])
    best = chance.argmax() if chance.max() > 0.2 else -1
    axis.barh(VOCAB, chance, color=["C1" if i == best else "C0" for i in range(len(VOCAB))])
    axis.set(title=title, xlim=(0, 1.1), xticks=[0, 0.5, 1])
    axis.set_xticklabels(["0%", "50%", "100%"])
    if best >= 0:
        axis.text(chance[best], best, f" {chance[best]:.0%}", va="center", ha="left" if chance[best] < 0.8 else "right", color=None if chance[best] < 0.8 else "white")
axes[0].invert_yaxis()
figure.suptitle('"the cat sat on the …"')
plt.show()

# %% after: generate
# ### See it: take a part out
#
# The chance the model gives to the right word, whole and with one part silenced. Without the first attention, it no
# longer knows the word before, so phrases and repeats are both gone. The first MLP holds all the usual words.
questions = [("the cat", "sat", "a usual word"), ("the cat sat on the", "mat", "a phrase"), ("the red dog ran to the red", "dog", "a repeat")]
silenced = [("nothing", None), ("attention 1", (0, "attention", "o")), ("MLP 1", (0, "mlp", "down")), ("attention 2", (1, "attention", "o")), ("MLP 2", (1, "mlp", "down"))]
table = []
for text, right, _ in questions:
    row = []
    for _, part in silenced:
        cut = build_model()
        if part:
            number, kind, name = part
            cut["blocks"][number][kind][name][:] = 0
        row.append(softmax(forward(cut, encode(text))[0][-1])[VOCAB.index(right)])
    table.append(row)
figure, axis = plt.subplots(figsize=(7.2, 3))
axis.imshow(table, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
for (r, c), chance in np.ndenumerate(table):
    axis.text(c, r, f"{chance:.0%}", ha="center", va="center", color="white" if chance > 0.5 else "black")
axis.grid(False)
axis.set_xticks(range(5), [name for name, _ in silenced])
axis.set_yticks(range(3), [f"{text} … {right}\n({kind})" for text, right, kind in questions])
axis.set_xlabel("what was taken out")
plt.show()
