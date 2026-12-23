"""A retrieval pipeline: chunk, search by keyword, fuse with another search, rerank, build the prompt, measure.

Fill in every TODO, then run pytest. A chunk is a string. Search results are lists of chunk numbers, best first.
"""

import math  # noqa: F401 (you will need it)
import re
from collections import Counter


def words(text):
    """Lower-case words and codes, so "Error E-1042!" gives ["error", "e-1042"]. Written for you."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def chunk(text, size, overlap):
    """Split a text into chunks of `size` words. Each one starts `size - overlap` words after the last.

    Split and join on spaces. Stop as soon as a chunk reaches the end of the text, so no chunk repeats only old words.
    """
    # TODO 1. Split on spaces. Start a chunk every size - overlap words.
    # TODO 2. Stop once a chunk has reached the last word.
    raise NotImplementedError("chunk")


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
        # TODO 3. For each different word of the query that is in chunk i, add idf · tf.
        #         self.counts[i][word], self.document_frequency[word] and self.lengths[i] have what you need.
        raise NotImplementedError("score")

    def search(self, query, limit):
        """Numbers of the best chunks, best first. Leave out chunks that score 0. Ties go to the lower number."""
        # TODO 4. Score every chunk, drop the zeros, sort, and return the first `limit` numbers.
        raise NotImplementedError("search")


def fuse(rankings, constant=60):
    """Reciprocal rank fusion. Merge several result lists into one.

    A chunk scores 1 / (constant + rank) for each list it is in, with rank counted from 1.
    Ranks can be compared between searches; their raw scores cannot. Ties go to the lower number.
    """
    # TODO 5. Add up 1 / (constant + rank) for each chunk over all lists, then sort.
    raise NotImplementedError("fuse")


def rerank(query, candidates, chunks, relevance, depth, k):
    """Look closely at the first `depth` candidates and return the best k, best first.

    relevance(query, text) is slow but accurate, so call it once per candidate, and never past `depth`.
    Ties keep the order the search gave.
    """
    # TODO 6. Score the first `depth` candidates, sort by score, and return k of them.
    raise NotImplementedError("rerank")


def build_prompt(question, chosen, chunks, max_words):
    """Put the chosen chunks and the question into a prompt. Returns (prompt, the numbers used).

    Add each chunk as "[number] text", in order, until the next one would bring the total above max_words
    (count the words of the chunk texts only). Then the exact lines below, joined with newlines.
    """
    # TODO 7. Take chunks in order while they fit in the budget.
    # TODO 8. Join these lines:
    #           Answer from the sources below and cite them like [3].
    #           If they do not contain the answer, say that you could not find it.
    #           [number] text        (one line for each chunk used)
    #           Question: ...
    raise NotImplementedError("build_prompt")


def recall_at_k(results, correct, k):
    """Share of questions whose correct chunk is among the first k results.

    results is one ranked list per question; correct is one chunk number per question.
    """
    # TODO 9. Count the questions whose correct chunk is in results[:k], and divide by all questions.
    raise NotImplementedError("recall_at_k")
