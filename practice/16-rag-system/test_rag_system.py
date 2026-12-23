"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import math
import os

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))

CHUNKS = [
    "Error E-1042 means the card was declined by the bank",
    "Error E-2210 means the session has expired and you must sign in again",
    "You can get your money back within 30 days of buying",
    "Deliveries take two to five days and tracking is sent by email",
    "To change your password open settings and choose security",
]


def test_chunks_overlap():
    assert impl.chunk("a b c d e f g h", 4, 1) == ["a b c d", "d e f g", "g h"]


def test_no_chunk_repeats_only_old_words():
    assert impl.chunk("a b c d e f", 4, 2) == ["a b c d", "c d e f"]
    assert impl.chunk("a b", 4, 2) == ["a b"]


def test_overlap_keeps_every_short_passage_whole():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = impl.chunk(text, 50, 10)
    parts = text.split()
    for start in range(0, 490):
        passage = " ".join(parts[start : start + 10])
        assert any(f" {passage} " in f" {c} " for c in chunks)


def test_bm25_score_by_hand():
    index = impl.KeywordIndex(["red red blue", "blue green yellow"])
    # "red" is in 1 of 2 chunks: idf = ln(1 + 1.5 / 1.5). Both lengths are average, so tf = 2 x 2.5 / (2 + 1.5).
    assert index.score("red", 0) == pytest.approx(math.log(2) * 5 / 3.5)
    assert index.score("red red", 0) == pytest.approx(index.score("red", 0))
    assert index.score("red", 1) == 0


def test_keyword_search_finds_exact_codes():
    index = impl.KeywordIndex(CHUNKS)
    assert index.search("What is error E-1042?", 3)[0] == 0
    assert index.search("e-2210", 3) == [1]


def test_keyword_search_misses_other_words_for_the_same_thing():
    assert 2 not in impl.KeywordIndex(CHUNKS).search("refund policy", 5)


def test_fusion_rewards_agreement():
    assert impl.fuse([[7, 3, 5], [4, 3, 6]])[0] == 3
    assert impl.fuse([[7, 3], [7, 3]]) == [7, 3]


def test_fusion_keeps_what_only_one_search_found():
    assert impl.fuse([[1, 2], []]) == [1, 2]
    assert sorted(impl.fuse([[1], [2]])) == [1, 2]


def test_hybrid_search_handles_both_kinds_of_question():
    index = impl.KeywordIndex(CHUNKS)
    by_meaning = {"refund policy": [2, 3, 1], "e-1042": [1, 0, 4]}  # what an embedding search might return
    for question, answer in [("refund policy", 2), ("e-1042", 0)]:
        assert impl.fuse([by_meaning[question], index.search(question, 3)])[0] == answer


def test_reranking_looks_only_as_deep_as_asked():
    seen = []

    def relevance(query, text):
        seen.append(text)
        return len(text)

    chunks = ["a", "bbbb", "cc", "ddddd"]
    assert impl.rerank("q", [0, 2, 1, 3], chunks, relevance, depth=3, k=2) == [1, 2]
    assert sorted(seen) == ["a", "bbbb", "cc"]


def test_the_prompt_respects_its_budget():
    prompt, used = impl.build_prompt("Why was my card declined?", [0, 2, 3], CHUNKS, max_words=22)
    assert used == [0, 2]
    lines = prompt.split("\n")
    assert lines[2] == f"[0] {CHUNKS[0]}" and lines[3] == f"[2] {CHUNKS[2]}"
    assert lines[-1] == "Question: Why was my card declined?" and len(lines) == 5
    assert "could not find it" in lines[1]


def test_recall_at_k():
    results = [[1, 2, 3], [4, 5, 6], [7, 8, 9], []]
    assert impl.recall_at_k(results, [1, 6, 0, 2], 1) == 0.25
    assert impl.recall_at_k(results, [1, 6, 0, 2], 3) == 0.5
