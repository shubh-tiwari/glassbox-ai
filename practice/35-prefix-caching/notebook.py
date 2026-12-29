"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: BlockStore
# ### See it: where does it hurt to change something?
#
# A prompt of 4,000 tokens that is sent twice, with a single token changed in between. The line shows how many tokens
# your store can reuse, for every place of that change. A date in the first line ruins everything after it. The same
# date at the end costs almost nothing. The steps are the blocks: the block with the change is always lost.
import random

import matplotlib.pyplot as plt

prompt = [random.Random(1).randrange(50_000) for _ in range(4000)]

for block in [64, 512]:
    store = BlockStore(1000)
    keys = block_keys(prompt, block)
    store.release(keys[: store.take(keys)])
    places = range(0, 4000, 10)
    reused = [store.match(block_keys([*prompt[:place], -1, *prompt[place + 1 :]], block)) * block for place in places]
    plt.step(places, reused, where="post", label=f"blocks of {block}")

plt.title("Tokens reused from the first prompt")
plt.xlabel("place of the changed token")
plt.ylabel("tokens")
plt.legend()
plt.show()

# %% after: BlockStore
# ### See it: how much room is enough?
#
# 40 people chat, in random order. All chats begin with the same 1,024 tokens of instructions, and every message makes
# them 256 tokens longer. With little room, only the shared instructions survive between two messages. With enough
# room, nearly everything but the new message is reused.
def reuse(room, chats=40, messages=600, block=64):
    rng, store = random.Random(0), BlockStore(room)
    texts = [[*range(1024)] for _ in range(chats)]
    read = total = 0
    for _ in range(messages):
        who = rng.randrange(chats)
        texts[who] += [rng.randrange(50_000) for _ in range(256)]
        chain = block_keys(texts[who], block)
        total += len(texts[who])
        read += store.match(chain) * block
        store.release(chain[: store.take(chain)])
    return 100 * read / total


rooms = [25, 50, 100, 200, 400, 800, 1600, 3200]
plt.plot(rooms, [reuse(room) for room in rooms], marker="o")
plt.xscale("log")
plt.xticks(rooms, rooms)
plt.minorticks_off()
plt.ylim(0, 100)
plt.title("Share of all prompt tokens that is reused")
plt.xlabel("room in the store, in blocks of 64 tokens")
plt.ylabel("%")
plt.show()

# %% after: prompt_price
# ### See it: what does a long chat cost?
#
# One chat of 30 messages. Every message sends the whole conversation again, so without reuse the bill grows faster
# and faster. With reuse, the old part costs a tenth. The price is $3 for a million tokens.
costs = {"nothing reused": 0, "earlier messages reused": 1}

for label, reusing in costs.items():
    spent, bill = 0.0, []
    for message in range(30):
        length = 1024 + 512 * (message + 1)
        matched = (length - 512) // 64 if reusing and message > 0 else 0
        spent += prompt_price(length, matched, 64, 3 / 1e6)
        bill.append(100 * spent)
    plt.plot(range(1, 31), bill, label=label)

plt.ylim(bottom=0)
plt.title("Price of the prompts so far")
plt.xlabel("message")
plt.ylabel("cents")
plt.legend()
plt.show()
