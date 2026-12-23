"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
MEMORIES = EXPECTED["memories"]


def test_terms_lowercases_and_drops_stopwords():
    assert impl.terms("The Tests are in the test-folder") == ["tests", "test", "folder"]


def test_rare_terms_weigh_more():
    idf, _ = impl.build_index(MEMORIES)
    assert idf["postgres"] > idf["database"]  # one memory mentions Postgres, two mention a database
    for term, value in EXPECTED["idf"].items():
        assert idf[term] == pytest.approx(value, abs=1e-9)


def test_document_vectors_have_length_one():
    _, vectors = impl.build_index(MEMORIES)
    for vector in vectors:
        assert sum(weight**2 for weight in vector.values()) == pytest.approx(1)


@pytest.mark.parametrize("case", EXPECTED["ranked"], ids=lambda c: c["query"])
def test_ranking_matches_the_visualizer(case):
    hits = impl.rank(impl.build_index(MEMORIES), case["query"])
    assert len(hits) == len(MEMORIES)
    found = [hit for hit in hits if hit[1] > 0]
    assert [hit[0] for hit in found] == [hit["doc"] for hit in case["hits"]]
    for got, want in zip(found, case["hits"]):
        assert got[1] == pytest.approx(want["score"], abs=1e-9)
        assert sorted(got[2]) == sorted(want["matched"])


@pytest.mark.parametrize("case", EXPECTED["retrievals"], ids=lambda c: f'{c["query"]} k={c["k"]} min={c["min_score"]}')
def test_retrieve(case):
    hits = impl.retrieve(impl.build_index(MEMORIES), case["query"], case["k"], case["min_score"])
    assert [hit[0] for hit in hits] == case["docs"]


def test_an_identical_text_scores_one():
    best = impl.rank(impl.build_index(MEMORIES), MEMORIES[4])[0]
    assert best[0] == 4
    assert best[1] == pytest.approx(1)


def test_different_words_for_the_same_thing_do_not_match():
    # "automobile" and "car" mean the same, but share no letters this method can see
    assert impl.retrieve(impl.build_index(MEMORIES), "Where do I leave my automobile?") == []
