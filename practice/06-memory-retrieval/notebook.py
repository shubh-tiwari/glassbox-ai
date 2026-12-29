"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: build_index
# ### See it: which words does a memory stand for?
#
# The weights your index gives to the words of one memory. Words that appear in only one memory count most. "database"
# and "run" appear in others too, so they say less about this one. Change `number` to see another memory.
import matplotlib.pyplot as plt

notes = [
    "Deploys go out on Tuesday mornings. Never deploy on a Friday.",
    "The staging database is Postgres 15 in the eu-west region.",
    "Priya owns the payments service. Ask her before changing its retry logic.",
    "Run the tests with pnpm test. The integration tests need Docker running.",
    "The user prefers TypeScript over JavaScript for new services.",
    "The public API rate limit is 100 requests per minute for each key.",
    "Write documentation in British spelling.",
    "The billing job failed twice in June because of a timezone bug.",
    "Car parking at the office has to be booked a day ahead.",
    "The user's dog is called Biscuit.",
    "Production database backups run every night at 02:00 UTC.",
    "Feature flags live in the config service, not in environment variables.",
]
number = 10

index = build_index(notes)
vector = sorted(index[1][number].items(), key=lambda item: item[1])

plt.barh([word for word, _ in vector], [weight for _, weight in vector], height=0.7)
plt.grid(False, axis="y")
plt.title(notes[number])
plt.xlabel("weight")
plt.show()

# %% after: rank
# ### See it: what does each question find?
#
# Every question against every memory, scored by your `rank`. Most squares are 0: no word in common. The right memory is
# marked with a circle. The last two rows have no hit at all. There are memories about parking and about the dog, but
# the questions use other words for them.
asked = {
    "When can I deploy?": 0,
    "Which database does staging use?": 1,
    "How do I run the tests?": 3,
    "Who is responsible for payments?": 2,
    "When do the database backups run?": 10,
    "Where are the feature flags?": 11,
    "Where do I leave my automobile?": 8,
    "What is the name of the puppy?": 9,
}
table = [[score for _, score, _ in sorted(rank(index, question))] for question in asked]

plt.figure(figsize=(7.2, 3.6))
plt.imshow(table, cmap="Blues_r", vmin=0, vmax=0.8, aspect="auto")
plt.colorbar(label="score")
plt.plot(list(asked.values()), range(len(asked)), "o", markersize=13, markerfacecolor="none", color="C1", markeredgewidth=1.5)
plt.xticks(range(len(notes)))
plt.yticks(range(len(asked)), asked)
plt.grid(False)
plt.xlabel("memory")
plt.show()

# %% after: retrieve
# ### See it: how many memories should go into the prompt?
#
# The same eight questions, with more and more memories fetched for each. For six questions the right one comes first,
# so a larger `k` finds nothing new here and only adds memories the model has to read past. A minimum score removes
# those, and still finds the same six. The two questions in other words stay lost, whatever you choose: that takes an embedding model.
counts = range(1, 6)

figure, axes = plt.subplots(1, 2)
for smallest, label, size in [(0.0, "any score", 11), (0.3, "score of at least 0.3", 5)]:
    found, extra = [], []
    for k in counts:
        fetched = [([doc for doc, _, _ in retrieve(index, question, k, smallest)], right) for question, right in asked.items()]
        found.append(sum(right in docs for docs, right in fetched))
        extra.append(sum(len(docs) - (right in docs) for docs, right in fetched))
    axes[0].plot(counts, found, marker="o", markersize=size, label=label)
    axes[1].plot(counts, extra, marker="o", markersize=size, label=label)
axes[0].set(title="Questions with the right memory", ylim=(0, 8.4), xlabel="k", xticks=counts)
axes[1].set(title="Useless memories in the prompts", ylim=(0, None), xlabel="k", xticks=counts)
axes[0].legend(loc="lower right")
plt.show()
