"""Find the memories that matter for a question: TF-IDF and cosine similarity. Fill in every TODO, then run pytest."""

import math
import re
from collections import Counter

STOPWORDS = set("a an and are as at be by for from has have i in is it its of on or that the this to was were what when where which who will with you your my me we do does did how".split())


def terms(text):
    """Lower-cased words without stopwords. No stemming: "tests" and "test" are different terms."""
    # TODO 1. Lower-case the text, find every run of letters and digits, drop the stopwords.
    raise NotImplementedError("terms")


def unit_vector(counts, idf):
    """TF-IDF weights for one text, scaled to length 1. Terms the index has never seen are dropped."""
    # TODO 2. Weight each term the index knows by count × idf.
    # TODO 3. Divide by the vector's length so it has length 1. Return {} if nothing is left.
    raise NotImplementedError("unit_vector")


def build_index(documents):
    """Returns (idf, vectors): how rare each term is, and one unit vector per document.

    idf = ln((N + 1) / (df + 1)) + 1, where df is the number of documents containing the term.
    """
    # TODO 4. Count the terms of each document, then count how many documents contain each term (df).
    # TODO 5. idf = ln((N + 1) / (df + 1)) + 1. Return it with one unit vector per document.
    raise NotImplementedError("build_index")


def rank(index, query):
    """Every document scored against the query, best first. Returns a list of (doc, score, matched_terms).

    The score is the cosine similarity: the dot product of two unit vectors. Ties keep document order.
    """
    # TODO 6. Turn the query into a unit vector with the same idf.
    # TODO 7. Score each document by the dot product over the terms they share; record those terms.
    # TODO 8. Sort by score, highest first; ties keep document order.
    raise NotImplementedError("rank")


def retrieve(index, query, k=3, min_score=0.0):
    """The memories to put in the prompt: at most k, each scoring above 0 and at least min_score."""
    # TODO 9. Keep hits that score above 0 and at least min_score, then take the first k.
    raise NotImplementedError("retrieve")
