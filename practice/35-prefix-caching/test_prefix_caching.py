"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import random
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def tokens(parts):
    """Made-up token numbers for named parts: the same name always gives the same tokens."""
    out = []
    for name, length in parts:
        rng = random.Random(name)
        out += [rng.randrange(50_000) for _ in range(length)]
    return out


def filled(room, *chains):
    store = impl.BlockStore(room)
    for keys in chains:
        store.release(keys[: store.take(keys)])
    return store


@pytest.mark.parametrize("case", EXPECTED["matches"], ids=lambda c: f"{c['blocks']} blocks of {c['block']}")
def test_the_same_matches_as_on_the_page(case):
    a, b = (impl.block_keys(tokens(case[name]), case["block"]) for name in "ab")
    assert filled(1000, a).match(b) == case["blocks"]


def test_only_full_blocks_get_a_key():
    assert [len(impl.block_keys(list(range(n)), 4)) for n in (0, 3, 4, 11, 12)] == [0, 0, 1, 2, 3]


def test_the_same_block_after_another_start_has_another_key():
    a, b = impl.block_keys([1, 1, 5, 6], 2), impl.block_keys([2, 2, 5, 6], 2)
    assert a[1] != b[1]


def test_tokens_are_not_run_together():
    assert impl.block_keys([1, 23], 2) != impl.block_keys([12, 3], 2)


def test_a_salt_keeps_customers_apart():
    prompt = list(range(8))
    assert not set(impl.block_keys(prompt, 2, salt="a")) & set(impl.block_keys(prompt, 2, salt="b"))


def test_a_match_ends_at_the_first_missing_block():
    store = filled(10, ["a", "b", "c", "d"])
    assert store.match(["a", "b", "x", "d"]) == 2
    assert store.match(["b", "c"]) == 2 and store.match([]) == 0


def test_the_end_of_a_chain_is_dropped_first():
    store = filled(4, ["a", "b", "c", "d"], ["x", "y"])
    assert store.match(["a", "b", "c", "d"]) == 2
    assert store.match(["x", "y"]) == 2


def test_the_least_recently_used_chain_is_dropped_first():
    store = filled(4, ["a", "b"], ["p", "q"], ["a", "b"], ["x"])
    assert store.match(["p", "q"]) == 1
    assert store.match(["a", "b"]) == 2


def test_the_shared_start_survives():
    store = filled(5, *(["rules", "more rules", f"chat {i}", f"end {i}"] for i in range(20)))
    assert store.match(["rules", "more rules"]) == 2


def test_blocks_in_use_are_never_dropped():
    store = impl.BlockStore(3)
    assert store.take(["a", "b"]) == 2
    assert store.take(["x", "y", "z"]) == 1  # room for one more, and nothing may leave
    assert store.match(["a", "b"]) == 2
    store.release(["a", "b"])
    assert store.take(["x", "y", "z"]) == 3
    assert store.match(["a"]) == 0


def test_a_request_never_drops_its_own_start():
    store = filled(3, ["a", "b", "c"])
    assert store.take(["a", "p", "q", "r"]) == 3
    assert store.match(["a", "p", "q"]) == 3


def test_two_requests_can_use_the_same_block():
    store = impl.BlockStore(1)
    store.take(["a"])
    store.take(["a"])
    store.release(["a"])
    assert store.take(["x"]) == 0
    store.release(["a"])
    assert store.take(["x"]) == 1


def test_the_store_never_holds_a_block_without_its_start():
    rng, store = random.Random(3), impl.BlockStore(30)
    chains = [[f"{c}:{i}" if i >= 3 else f"rules:{i}" for i in range(rng.randint(4, 12))] for c in range(25)]
    for _ in range(400):
        keys = rng.choice(chains)
        store.release(keys[: store.take(keys)])
        assert len(store.users) <= 30
        for chain in chains:
            held = [key in store.users for key in chain]
            assert held == sorted(held, reverse=True)


def test_the_last_token_is_always_read():
    assert impl.tokens_to_read(1000, 3, 256) == 232
    assert impl.tokens_to_read(1024, 4, 256) == 1


def test_time_and_price():
    assert impl.first_token_seconds(5000, 0, 256, 10_000) == pytest.approx(0.5)
    assert impl.first_token_seconds(5000, 16, 256, 10_000, waiting=0.2) == pytest.approx(0.2904)
    assert impl.prompt_price(5000, 0, 256, 2.0) == pytest.approx(10_000)
    assert impl.prompt_price(5000, 16, 256, 2.0) == pytest.approx(2.0 * (904 + 409.6))


@pytest.mark.parametrize(
    "matches, waits, server",
    [
        ([0, 5, 3], [0.0, 0.3, 0.0], 1),
        ([0, 5, 3], [0.0, 0.6, 0.0], 0),
        ([4, 4, 4], [0.3, 0.1, 0.2], 1),
        ([2, 2], [0.0, 0.0], 0),
        ([0, 9], [5.0, 5.4], 1),
    ],
    ids=["best match", "too long a line", "equal matches", "all equal", "everyone is busy"],
)
def test_choose_server(matches, waits, server):
    assert impl.choose_server(matches, waits, patience=0.5) == server


def test_first_difference():
    assert impl.first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert impl.first_difference([1, 2], [1, 2, 3]) == 2
    assert impl.first_difference([1, 2], [1, 2]) is None
