"""A whole language model, from text to the next word, with weights that were set by hand.

Reference answer.
A text is a row of T tokens. Inside the model, each token is a vector with d numbers, so a text is an array (T, d).
"""

import numpy as np

VOCAB = ["<s>", "<?>", "the", "red", "cat", "dog", "sat", "ran", "on", "to", "mat", "house", "."]
USUAL = {"the": "cat", "red": "mat", "cat": "sat", "dog": "ran", "sat": "on", "ran": "to", "on": "the", "to": "the", "mat": ".", "house": ".", ".": "the"}
PHRASES = {("on", "the"): "mat", ("to", "the"): "house"}
LONGEST = 32  # the model has a place for this many tokens


def softmax(x):
    """Softmax over the last axis. Given."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def build_model():
    """The model as a dict of arrays. Training would find such weights; these were written by hand. Given.

    Each vector has four parts: its own word, its place in the text, the word before it, and a guess for the next word.
    Block 1: attention fetches the word before. The MLP knows which word usually follows (USUAL).
    Block 2: attention looks for an earlier place after the same word, and copies what came there. The MLP knows PHRASES.
    """
    v, p = len(VOCAB), LONGEST
    d = 3 * v + p
    word, place, before, guess = 0, v, v + p, 2 * v + p  # where each part begins
    number = {w: i for i, w in enumerate(VOCAB)}

    def attention_weights():
        return {name: np.zeros((d, p)) for name in ("q", "k", "v")} | {"o": np.zeros((p, d))}

    one, two = attention_weights(), attention_weights()
    for i in range(p):
        one["k"][place + i, i] = 1.0
        one["q"][place + i, max(i - 1, 0)] = 4.0
    for i in range(v):
        one["v"][word + i, i] = one["o"][i, before + i] = 0.4
        two["q"][word + i, i] = 4.0
        two["k"][before + i, i] = 1.0
        two["q"][word + i, v] = 2.0  # if no earlier place fits, look at the start
        if i > 1:
            two["v"][word + i, i] = two["o"][i, guess + i] = 0.6
    two["k"][word, v] = 1.0

    first = {"up": np.zeros((d, len(USUAL))), "bias": np.full(len(USUAL), -2.0), "down": np.zeros((len(USUAL), d))}
    for n, (a, b) in enumerate(USUAL.items()):
        first["up"][word + number[a], n] = 1.0
        first["down"][n, guess + number[b]] = 0.4
    second = {"up": np.zeros((d, len(PHRASES))), "bias": np.full(len(PHRASES), -4.2), "down": np.zeros((len(PHRASES), d))}
    for n, ((a, b), c) in enumerate(PHRASES.items()):
        second["up"][before + number[a], n] = second["up"][word + number[b], n] = 1.0
        second["down"][n, guess + number[c]] = 4.0

    embed = np.zeros((v, d))
    embed[:, word : word + v] = np.eye(v)
    places = np.zeros((p, d))
    places[:, place : place + p] = np.eye(p)
    output = np.zeros((d, v))
    output[guess : guess + v] = np.eye(v)
    return {"embed": embed, "places": places, "blocks": [{"attention": one, "mlp": first}, {"attention": two, "mlp": second}], "output": output}


def encode(text):
    """The token numbers of a text: first the start token "<s>", then one for each word. Words are split at spaces.

    A word that is not in VOCAB becomes "<?>".
    """
    known = {word: i for i, word in enumerate(VOCAB)}
    return [known["<s>"]] + [known.get(word, known["<?>"]) for word in text.split()]


def embed(model, ids):
    """The vectors that go into the first block, an array (T, d): the row of each word plus the row of its place."""
    return model["embed"][ids] + model["places"][: len(ids)]


def rms_norm(x):
    """Divide every vector (the last axis) by the root of the mean of its squares, so that all have the same size."""
    return x / np.sqrt((x**2).mean(axis=-1, keepdims=True))


def attention(x, w):
    """One attention head. x is (T, d). Returns (weights (T, T), output (T, d)).

    Queries, keys and values are x @ w["q"], x @ w["k"] and x @ w["v"], each (T, D). Scores are q · k ÷ √D.
    No token may look at a later one. The mix of the values goes through w["o"], back to d numbers.
    """
    q, k, v = x @ w["q"], x @ w["k"], x @ w["v"]
    scores = q @ k.T / np.sqrt(k.shape[1])
    scores = np.where(np.tri(len(x), dtype=bool), scores, -np.inf)
    weights = softmax(scores)
    return weights, weights @ v @ w["o"]


def mlp(x, w):
    """The feed-forward part: each token on its own. x @ up + bias, negative numbers become 0, then @ down."""
    return np.maximum(x @ w["up"] + w["bias"], 0) @ w["down"]


def block(x, w):
    """One layer: add what the attention finds to x, then add what the MLP makes of the result.

    Each part reads a normalized copy. The path itself is never normalized: things are only added to it.
    """
    x = x + attention(rms_norm(x), w["attention"])[1]
    return x + mlp(rms_norm(x), w["mlp"])


def read_out(model, x):
    """Scores for the next word after each token, an array (T, words): normalize, then @ model["output"]."""
    return rms_norm(x) @ model["output"]


def forward(model, ids):
    """The whole model. Returns (scores of read_out, states). states: x after the embedding and after each block."""
    x = embed(model, ids)
    states = [x]
    for w in model["blocks"]:
        x = block(x, w)
        states.append(x)
    return read_out(model, x), states


def generate(model, text, count):
    """Write `count` more words, always the one with the highest score. Returns the whole text, without "<s>".

    The new word becomes part of the input for the next one.
    """
    ids = encode(text)
    for _ in range(count):
        ids.append(int(forward(model, ids)[0][-1].argmax()))
    return " ".join(VOCAB[i] for i in ids[1:])
