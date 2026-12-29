"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: chunk
# ### See it: what is overlap good for?
#
# A text of 2,000 words, in chunks of 50. An answer is a passage of a few words, anywhere in the text. The line shows
# how many of these passages are in no chunk as a whole, because a border runs through them. As soon as the overlap is
# nearly as long as the passage, that no longer happens. The price is on the right: more chunks to store and to
# search.
import matplotlib.pyplot as plt

text = " ".join(f"w{i}" for i in range(2000))
overlaps = [0, 5, 10, 15, 20, 25, 30]


def cut_passages(chunks, length):
    spans = []
    for c in chunks:
        parts = c.split()
        spans.append((int(parts[0][1:]), int(parts[-1][1:])))
    starts = range(0, 2000 - length + 1)
    return 100 * sum(not any(a <= s and s + length - 1 <= b for a, b in spans) for s in starts) / len(starts)


figure, axes = plt.subplots(1, 2)
for length in [10, 20]:
    axes[0].plot(overlaps, [cut_passages(chunk(text, 50, o), length) for o in overlaps], marker="o", label=f"{length} words")
axes[0].set(title="Passages that are cut", xlabel="overlap, in words", ylabel="%")
axes[0].legend()
axes[1].plot(overlaps, [len(chunk(text, 50, o)) for o in overlaps], marker="o", color="gray")
axes[1].set(title="Chunks", xlabel="overlap, in words", ylim=(0, None))
plt.show()

# %% after: KeywordIndex
# ### See it: what does a keyword search see?
#
# The BM25 score of each question for each text. An error code is rare, so it gives a clear winner. The word "the" is
# in nearly all texts and counts for little. The last question gets nothing from the text about money: the words are
# different, though the meaning is the same.
texts = {
    "E-1042": "Error E-1042 means the card was declined by the bank",
    "E-2210": "Error E-2210 means the session has expired and you must sign in again",
    "money back": "You can get your money back within 30 days of buying",
    "delivery": "Deliveries take two to five days and the tracking is sent by email",
    "password": "To change the password open settings and choose security",
}
questions = ["error e-1042", "error in the session", "change my password", "the refund policy"]
index = KeywordIndex(list(texts.values()))
table = [[index.score(question, i) for i in range(len(texts))] for question in questions]

plt.imshow(table, cmap="Blues", vmin=0, vmax=5, aspect="auto")
for row, line in enumerate(table):
    for column, value in enumerate(line):
        plt.text(column, row, f"{value:.1f}", ha="center", va="center", color="white" if value > 2.5 else "black")
plt.xticks(range(len(texts)), list(texts))
plt.yticks(range(len(questions)), questions)
plt.grid(False)
plt.title("BM25 score")
plt.show()

# %% after: recall_at_k
# ### See it: are two searches better than one?
#
# Eight questions for twelve short texts. Some have typing mistakes, some have a code. The second search compares
# groups of three letters, so it forgives mistakes, but it also likes texts that only look similar. Because of the
# mistakes, it is the better one here, and the keywords find only half. Your `fuse` lands between them at first and
# finds everything from k = 4 on. So fusing does not beat the better search. It protects you when you do not know
# which one that will be.
library = [
    *texts.values(),
    "Error E-1043 means the card number is not complete",
    "Error E-2211 means the browser blocks cookies",
    "To change the address open orders and choose edit",
    "Gift cards are valid for three years and cannot be exchanged for cash",
    "Damaged goods are replaced free of charge if you send a photo",
    "The newsletter can be stopped with the link at the end of every email",
    "Invoices are in your account under orders and can be downloaded",
]
asked = [
    ("e-1042", 0), ("what does e-2211 mean", 6), ("chagne my pasword", 4), ("trackin of deliverys", 3),
    ("adress of my order", 7), ("downlod invoice", 11), ("stop the newsleter", 10), ("goods arrived damaged", 9),
]


def threes(string):
    joined = " " + " ".join(words(string)) + " "
    return {joined[i : i + 3] for i in range(len(joined) - 2)}


def by_letters(question):
    scores = [len(threes(question) & threes(t)) / len(threes(question)) for t in library]
    return sorted(range(len(library)), key=lambda i: -scores[i])[:6]


everything = KeywordIndex(library)
keyword = [everything.search(q, 6) for q, _ in asked]
letters = [by_letters(q) for q, _ in asked]
both = [fuse([a, b]) for a, b in zip(keyword, letters)]
right_ones = [i for _, i in asked]

for label, found, marker in [("keywords", keyword, "o"), ("groups of letters", letters, "s"), ("both, fused", both, "D")]:
    plt.plot(range(1, 6), [100 * recall_at_k(found, right_ones, k) for k in range(1, 6)], marker=marker, label=label)
plt.ylim(0, 105)
plt.xticks(range(1, 6))
plt.title("Questions whose text is among the first k")
plt.xlabel("k")
plt.ylabel("%")
plt.legend(loc="lower right")
plt.show()
