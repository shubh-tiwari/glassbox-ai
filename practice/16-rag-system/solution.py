"""A retrieval pipeline: chunk, search by keyword, fuse with another search, rerank, build the prompt, measure.

Reference answer. A chunk is a string. Search results are lists of chunk numbers, best first.
"""

import math
import re
from collections import Counter


def words(text):
    """Lower-case words and codes, so "Error E-1042!" gives ["error", "e-1042"]. Written for you."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def chunk(text, size, overlap):
    """Split a text into chunks of `size` words. Each one starts `size - overlap` words after the last.

    Split and join on spaces. Stop as soon as a chunk reaches the end of the text, so no chunk repeats only old words.
    """
    parts = text.split()
    chunks = []
    for start in range(0, len(parts), size - overlap):
        chunks.append(" ".join(parts[start : start + size]))
        if start + size >= len(parts):
            break
    return chunks


class KeywordIndex:
    """BM25, the standard keyword search."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(words(c)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.document_frequency = Counter(word for c in self.counts for word in c)

    def score(self, query, i):
        """BM25 score of chunk i: over each different word of the query, add idf x tf.

        idf = ln(1 + (N - n + 0.5) / (n + 0.5)), with n of the N chunks containing the word
        tf  = f x (k1 + 1) / (f + k1 x (1 - b + b x length / average length)), with f the count in this chunk
        """
        total = 0.0
        for word in set(words(query)):
            f = self.counts[i][word]
            if f == 0:
                continue
            n = self.document_frequency[word]
            idf = math.log(1 + (len(self.counts) - n + 0.5) / (n + 0.5))
            total += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average))
        return total

    def search(self, query, limit):
        """Numbers of the best chunks, best first. Leave out chunks that score 0. Ties go to the lower number."""
        scores = [(self.score(query, i), i) for i in range(len(self.counts))]
        ranked = sorted((s for s in scores if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [i for _, i in ranked[:limit]]


def fuse(rankings, constant=60):
    """Reciprocal rank fusion. Merge several result lists into one.

    A chunk scores 1 / (constant + rank) for each list it is in, with rank counted from 1.
    Ranks can be compared between searches; their raw scores cannot. Ties go to the lower number.
    """
    totals = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            totals[i] += 1 / (constant + rank)
    return sorted(totals, key=lambda i: (-totals[i], i))


def rerank(query, candidates, chunks, relevance, depth, k):
    """Look closely at the first `depth` candidates and return the best k, best first.

    relevance(query, text) is slow but accurate, so call it once per candidate, and never past `depth`.
    Ties keep the order the search gave.
    """
    scores = {i: relevance(query, chunks[i]) for i in candidates[:depth]}
    return sorted(scores, key=lambda i: -scores[i])[:k]


def build_prompt(question, chosen, chunks, max_words):
    """Put the chosen chunks and the question into a prompt. Returns (prompt, the numbers used).

    Add each chunk as "[number] text", in order, until the next one would bring the total above max_words
    (count the words of the chunk texts only). Then the exact lines below, joined with newlines.
    """
    used, total = [], 0
    for i in chosen:
        length = len(chunks[i].split())
        if total + length > max_words:
            break
        used.append(i)
        total += length
    lines = [
        "Answer from the sources below and cite them like [3].",
        "If they do not contain the answer, say that you could not find it.",
        *(f"[{i}] {chunks[i]}" for i in used),
        f"Question: {question}",
    ]
    return "\n".join(lines), used


def recall_at_k(results, correct, k):
    """Share of questions whose correct chunk is among the first k results.

    results is one ranked list per question; correct is one chunk number per question.
    """
    return sum(c in r[:k] for r, c in zip(results, correct)) / len(correct)
