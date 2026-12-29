"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: allowed_tokens
# ### See it: how much choice is there really?
#
# An order as JSON, symbol by symbol. The bars show how many of 95 symbols your `allowed_tokens` lets through at each
# place. Inside the name nearly everything goes. Nearly everywhere else there is exactly one way on, and the model has
# nothing to decide.
import matplotlib.pyplot as plt

vocabulary = ["", *[chr(c) for c in range(32, 127)]]
matcher = Matcher(order_template(['"S"', '"M"', '"L"'], steps=False))
order = '{"name": "Ana", "size": "L", "count": 12}'
options = [len(allowed_tokens(matcher, walk(matcher, matcher.start(), order[:i]), vocabulary, 0)) for i in range(len(order))]

plt.bar(range(len(order)), options, width=0.8)
plt.yscale("log")
plt.yticks([1, 3, 10, 30, 95], [1, 3, 10, 30, 95])
plt.minorticks_off()
plt.ylim(0.7, 130)
plt.xticks(range(len(order)), list(order), fontsize=8)
plt.grid(False, axis="x")
plt.title("Symbols that fit at each place")
plt.show()

# %% after: masked
# ### See it: what happens to doubt?
#
# A customer orders a "small-ish" shirt. The model would like to say so, but the template allows only S, M and L. On
# the left are its own chances, on the right the same chances after your `masked`. The answer is valid now, and it
# looks fairly sure: 60% for S. That the model wanted to say something else can no longer be seen.
wishes = {"small-ish": 0.55, "unknown": 0.2, "S": 0.15, "M": 0.09, "L": 0.01}
after_mask = masked(list(wishes.values()), {2, 3, 4})

figure, axes = plt.subplots(1, 2, sharey=True)
for axis, title, values in [(axes[0], "the model alone", list(wishes.values())), (axes[1], "with the template", after_mask)]:
    bars = axis.barh(list(wishes), [100 * v for v in values], height=0.65)
    axis.bar_label(bars, fmt="%.0f%%", padding=3)
    axis.set(title=title, xticks=[], xlim=(0, 80))
    axis.grid(False)
axes[0].invert_yaxis()
plt.show()

# %% after: generate
# ### See it: valid is not the same as right
#
# A model that knows the order by heart, but slips now and then and picks any symbol. Alone, one slip in 41 symbols
# usually breaks the JSON. With your `generate`, nearly every answer is valid, and the few others only ran out of
# room. But the dashed line shows how many of them are also the right order. The template saves the form, not the
# content.
import random

signs = ["", *sorted(set(order) | set('SMLabcdefgh0123456789 '))]


def write_orders(slip, rules, runs=50):
    rng, valid, same = random.Random(0), 0, 0

    def model(text):
        wanted = signs.index(order[len(text)]) if len(text) < len(order) else 0
        return [slip / len(signs) + (1 - slip) * (i == wanted) for i in range(len(signs))]

    def choose(odds):
        return rng.choices(range(len(odds)), odds)[0]

    for _ in range(runs):
        if rules:
            text, complete_one = generate(model, matcher, signs, 0, 80, choose)
        else:
            text = ""
            while len(text) < 80 and (token := choose(model(text))):
                text += signs[token]
            complete_one = matcher.done(walk(matcher, matcher.start(), text))
        valid += complete_one
        same += text == order
    return 100 * valid / runs, 100 * same / runs


slips = [0, 0.01, 0.02, 0.05, 0.1, 0.2]
alone = [write_orders(slip, False, 300) for slip in slips]
ruled = [write_orders(slip, True) for slip in slips]
plt.plot([100 * s for s in slips], [v for v, _ in ruled], marker="o", label="with rules: valid")
plt.plot([100 * s for s in slips], [r for _, r in ruled], marker="o", color="C0", linestyle="--", label="with rules: right")
plt.plot([100 * s for s in slips], [v for v, _ in alone], marker="o", color="C1", label="alone: valid")
plt.ylim(0, 105)
plt.title("Answers of a model that slips")
plt.xlabel("chance to slip at each symbol, in %")
plt.ylabel("%")
plt.legend(loc="upper right", bbox_to_anchor=(1, 0.93))
plt.show()
