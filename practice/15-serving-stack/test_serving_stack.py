"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import os

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))

SYSTEM = list(range(100, 108))  # shared instructions: two blocks of four


def server(running, *prompts, capacity=100):
    cache = impl.PrefixCache(capacity)
    for p in prompts:
        cache.add(p)
    return {"cache": cache, "running": running}


def test_a_burst_passes_and_then_the_limit_holds():
    bucket = impl.TokenBucket(rate=2, burst=3)
    assert [bucket.allow(0) for _ in range(4)] == [True, True, True, False]


def test_the_bucket_refills_with_time_but_not_past_the_burst():
    bucket = impl.TokenBucket(rate=2, burst=3)
    for _ in range(3):
        bucket.allow(0)
    assert not bucket.allow(0.25)
    assert bucket.allow(0.5)
    assert [bucket.allow(100) for _ in range(4)] == [True, True, True, False]


def test_the_long_run_rate_is_the_rate():
    bucket = impl.TokenBucket(rate=5, burst=5)
    passed = sum(bucket.allow(i / 64) for i in range(64 * 60))  # 64 per second for a minute
    assert 300 <= passed <= 306


def test_only_full_blocks_get_a_key():
    assert impl.block_keys([1, 2, 3], 4) == []
    assert len(impl.block_keys(list(range(11)), 4)) == 2


def test_a_key_depends_on_everything_before_it():
    a, b = impl.block_keys([1, 2, 3, 4, 9, 9, 9, 9], 4), impl.block_keys([5, 6, 7, 8, 9, 9, 9, 9], 4)
    assert a[1] != b[1]
    assert a[0] == impl.block_keys([1, 2, 3, 4], 4)[0]


def test_shared_instructions_are_found():
    cache = impl.PrefixCache(100)
    cache.add(SYSTEM + [1, 2, 3, 4])
    assert cache.match(SYSTEM + [5, 6, 7, 8]) == 8
    assert cache.match(SYSTEM + [1, 2, 3, 4, 5]) == 12
    assert cache.match([0] + SYSTEM) == 0  # one extra token at the front and nothing matches


def test_the_least_recently_used_blocks_go_first():
    cache = impl.PrefixCache(4)
    first, second, third = [1] * 8, [2] * 8, [3] * 8
    cache.add(first)
    cache.add(second)
    cache.add(first)
    cache.add(third)
    assert (cache.match(first), cache.match(second), cache.match(third)) == (8, 0, 8)


def test_a_prompt_loses_its_end_before_its_beginning():
    cache = impl.PrefixCache(3)
    cache.add([1, 1, 1, 1, 2, 2, 2, 2])
    cache.add([3, 3, 3, 3, 4, 4, 4, 4])
    assert cache.match([1, 1, 1, 1, 2, 2, 2, 2]) == 4


def test_prefer_the_server_that_knows_the_prompt():
    servers = [server(1), server(3, SYSTEM), server(2)]
    assert impl.pick_server(servers, SYSTEM + [1, 2, 3, 4], slack=4) == 1


def test_but_not_if_it_is_much_busier():
    servers = [server(1), server(9, SYSTEM), server(2)]
    assert impl.pick_server(servers, SYSTEM + [1, 2, 3, 4], slack=4) == 0


def test_ties_go_to_the_least_busy_then_the_first():
    assert impl.pick_server([server(3), server(2), server(2)], SYSTEM, slack=4) == 1


def test_sizing_a_pool():
    load = dict(per_second=30, output_tokens=225, step_ms=30, read_ms=0.1, write_ms=0.5, headroom=0)
    assert impl.gpus_needed(read_tokens=2773.5, batch=33.35, **load) == 18  # instructions read every time
    assert impl.gpus_needed(read_tokens=773.5, batch=64, **load) == 9  # instructions cached


def test_headroom():
    load = dict(per_second=10, read_tokens=1000, output_tokens=100, batch=10, step_ms=10, read_ms=0.1, write_ms=1)
    assert impl.gpus_needed(**load, headroom=0) == 3
    assert impl.gpus_needed(**load, headroom=0.5) == 6
