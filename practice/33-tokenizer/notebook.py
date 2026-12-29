"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: encode
# ### See it: how fast does the text shrink?
#
# Your merges, learned from a short story, then used on the story and on a text they have never seen. The first merges
# help both, because they find common pairs such as "th" and "in". Later ones mostly help the story, whose
# words they repeat. A real tokenizer learns from far more text, so its 100,000 merges help everywhere.
import matplotlib.pyplot as plt

story = (
    "The old lighthouse stood at the end of the island. Every evening the keeper climbed the stairs and lit the lamp. "
    "The light went out over the water, and the ships in the distance knew where the rocks were. One winter evening "
    "the wind was so strong that the lamp went out. The keeper climbed the stairs again and again, and in the morning "
    "the ships were still there, waiting in the calm water behind the island."
)
other = "In the summer the children went to the river. They were swimming and fishing until the evening, and then they walked home."
learned = train(story, 200)
steps = range(0, len(learned) + 1, 5)

for label, text in [("the story", story), ("unseen text", other)]:
    plt.plot(steps, [100 * len(encode(text, learned[:n])) / len(text.encode()) for n in steps], label=label)

plt.ylim(0, 105)
plt.title("Tokens per 100 bytes")
plt.xlabel("merges")
plt.ylabel("tokens")
plt.legend()
plt.show()

# %% after: encode
# ### See it: which text is expensive?
#
# Tokens per letter or sign, with the merges learned above. They come from English only, so everything else falls back to
# single bytes. A Hindi letter takes three bytes and an emoji four or more. This is why the same question can cost more
# in one language than in another.
samples = {
    "English": "The keeper went home in the evening.",
    "German": "Der Wärter ging am Abend nach Hause.",
    "number": "3.14159265358979",
    "code": "for i in range(10): print(i)",
    "Hindi": "रखवाला शाम को घर गया।",
    "emoji": "🙂🚀🎉",
}
prices = [len(encode(text, learned)) / len(text) for text in samples.values()]

bars = plt.barh(list(samples), prices, height=0.7)
plt.bar_label(bars, fmt="%.1f", padding=4)
plt.gca().invert_yaxis()
plt.xlim(0, max(prices) * 1.12)
plt.grid(False, axis="y")
plt.title("Tokens per character")
plt.show()

# %% after: decode
# ### See it: where are the cuts?
#
# One sentence at four stages of training. Each box is one token, and `·` stands for a space. Letters grow into parts of
# words, and frequent words become a single token, with the space before them included. Try your own `sentence`.
sentence = "The ships waited in the morning."
stages = [0, 10, 40, len(learned)]

plt.figure(figsize=(7.2, 2.6))
for row, stage in enumerate(stages):
    at = 0
    for number, token in enumerate(encode(sentence, learned[:stage])):
        shown = decode([token], learned)
        plt.barh(row, len(shown) - 0.1, left=at, height=0.7, color=["C0", "C1"][number % 2], alpha=0.35)
        plt.text(at + len(shown) / 2 - 0.05, row, shown.replace(" ", "·"), ha="center", va="center")
        at += len(shown)
plt.yticks(range(len(stages)), [f"{stage} merges" for stage in stages])
plt.gca().invert_yaxis()
plt.xticks([])
plt.grid(False)
plt.show()
