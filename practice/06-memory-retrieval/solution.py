"""Find the memories that matter for a question: TF-IDF and cosine similarity. Reference answer."""

import math
import re
from collections import Counter

STOPWORDS = set("a an and are as at be by for from has have i in is it its of on or that the this to was were what when where which who will with you your my me we do does did how".split())


def terms(text):
    """Lower-cased words without stopwords. No stemming: "tests" and "test" are different terms."""
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


def unit_vector(counts, idf):
    """TF-IDF weights for one text, scaled to length 1. Terms the index has never seen are dropped."""
    weights = {term: count * idf[term] for term, count in counts.items() if term in idf}
    norm = math.sqrt(sum(weight * weight for weight in weights.values()))
    return {term: weight / norm for term, weight in weights.items()} if norm else {}


def build_index(documents):
    """Returns (idf, vectors): how rare each term is, and one unit vector per document.

    idf = ln((N + 1) / (df + 1)) + 1, where df is the number of documents containing the term.
    """
    counts = [Counter(terms(document)) for document in documents]
    df = Counter(term for count in counts for term in count)
    idf = {term: math.log((len(documents) + 1) / (n + 1)) + 1 for term, n in df.items()}
    return idf, [unit_vector(count, idf) for count in counts]


def rank(index, query):
    """Every document scored against the query, best first. Returns a list of (doc, score, matched_terms).

    The score is the cosine similarity: the dot product of two unit vectors. Ties keep document order.
    """
    idf, vectors = index
    q = unit_vector(Counter(terms(query)), idf)
    hits = []
    for doc, vector in enumerate(vectors):
        matched = [term for term in q if term in vector]
        hits.append((doc, sum(q[term] * vector[term] for term in matched), matched))
    return sorted(hits, key=lambda hit: (-hit[1], hit[0]))


def retrieve(index, query, k=3, min_score=0.0):
    """The memories to put in the prompt: at most k, each scoring above 0 and at least min_score."""
    return [hit for hit in rank(index, query) if hit[1] > 0 and hit[1] >= min_score][:k]
