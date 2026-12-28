"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import threading
import time
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def test_keeps_what_it_is_given():
    cache = impl.Cache(2)
    cache.set("a", 1, now=0)
    assert cache.get("a", now=5) == 1
    assert cache.get("b", now=5) is None


def test_the_least_recently_used_leaves():
    cache = impl.Cache(2)
    cache.set("a", 1, now=0)
    cache.set("b", 2, now=1)
    cache.get("a", now=2)
    cache.set("c", 3, now=3)
    assert [cache.get(k, now=4) for k in "abc"] == [1, None, 3]


def test_replacing_a_value_pushes_nobody_out():
    cache = impl.Cache(2)
    cache.set("a", 1, now=0)
    cache.set("b", 2, now=0)
    cache.set("a", 9, now=1)
    assert [cache.get(k, now=2) for k in "ab"] == [9, 2]


def test_copies_expire_and_using_them_does_not_help():
    cache = impl.Cache(2, ttl=10)
    cache.set("a", 1, now=0)
    assert cache.get("a", now=9.9) == 1
    assert cache.get("a", now=10) is None


def test_storing_again_starts_a_new_lifetime():
    cache = impl.Cache(2, ttl=10)
    cache.set("a", 1, now=0)
    cache.set("a", 2, now=8)
    assert cache.get("a", now=15) == 2


def favourites_after_a_scan(cache):
    for now in range(20):
        for key in ("x", "y", "z"):
            impl.read(cache, key, str.upper, now)
    for i in range(1000):
        impl.read(cache, f"old-{i}", str.upper, now=20)
    return [k for k in ("x", "y", "z") if cache.get(k, now=21)]


def test_a_scan_flushes_one_cache_and_not_the_other():
    assert favourites_after_a_scan(impl.Cache(10)) == []
    assert favourites_after_a_scan(impl.FadingCache(10)) == ["x", "y", "z"]


def test_a_tie_goes_to_the_least_recently_used():
    cache = impl.FadingCache(2)
    cache.set("a", 1, now=0)
    cache.set("b", 2, now=1)
    cache.set("c", 3, now=2)
    assert [cache.get(k, now=3) for k in "abc"] == [None, 2, 3]


def test_old_fame_wears_off():
    def survives(fades):
        cache = impl.FadingCache(2)
        cache.set("old", 1, now=0)
        for _ in range(100):
            cache.get("old", now=1)
        for _ in range(fades):
            cache.fade()
        cache.set("new", 2, now=2)
        for _ in range(5):
            cache.get("new", now=3)
        cache.set("newer", 3, now=4)
        return cache.get("old", now=5) is not None

    assert survives(fades=0)
    assert not survives(fades=8)


def test_read_loads_once():
    loads, cache = [], impl.Cache(2)
    load = lambda key: loads.append(key) or key * 2
    assert [impl.read(cache, "a", load, now) for now in range(3)] == ["aa"] * 3
    assert loads == ["a"]


def test_a_value_of_zero_is_still_a_value():
    loads, cache = [], impl.Cache(2)
    load = lambda key: loads.append(key) or 0
    assert [impl.read(cache, "a", load, now) for now in range(3)] == [0, 0, 0]
    assert loads == ["a"]


def test_a_write_is_seen_by_the_next_read():
    source, cache = {"a": 1}, impl.Cache(2)
    assert impl.read(cache, "a", source.get, now=0) == 1
    impl.write(cache, "a", 2, source.__setitem__)
    assert impl.read(cache, "a", source.get, now=1) == 2


def test_a_reader_during_the_write_does_not_bring_the_old_value_back():
    source, cache = {"a": 1}, impl.Cache(2)
    impl.read(cache, "a", source.get, now=0)

    def save(key, value):
        impl.read(cache, key, source.get, now=1)  # someone reads just before the change lands
        source[key] = value

    impl.write(cache, "a", 2, save)
    assert impl.read(cache, "a", source.get, now=2) == 2


def together(count, work):
    """Run work() in many threads that start at the same moment. Returns the results."""
    results, barrier = [], threading.Barrier(count)

    def run():
        barrier.wait()
        try:
            results.append(work())
        except Exception as error:
            results.append(error)

    threads = [threading.Thread(target=run, daemon=True) for _ in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert len(results) == count, "some threads never got an answer"
    return results


def slow_load(loads, fail=False):
    def load(key):
        loads.append(key)
        time.sleep(0.1)
        if fail:
            raise ValueError("the database is down")
        return key.upper()

    return load


def test_a_hundred_readers_one_fetch():
    loads, once = [], impl.OneFetch()
    assert together(100, lambda: once.get("a", slow_load(loads))) == ["A"] * 100
    assert loads == ["a"]


def test_different_keys_do_not_wait_for_each_other():
    loads, once, keys = [], impl.OneFetch(), iter("abcdefgh")
    start = time.monotonic()
    together(8, lambda: once.get(next(keys), slow_load(loads)))
    assert sorted(loads) == list("abcdefgh")
    assert time.monotonic() - start < 0.5  # one after another would take 0.8 s


def test_a_failure_reaches_everyone_and_is_not_kept():
    loads, once = [], impl.OneFetch()
    results = together(20, lambda: once.get("a", slow_load(loads, fail=True)))
    assert all(isinstance(r, ValueError) for r in results)
    assert once.get("a", slow_load(loads)) == "A"


@pytest.mark.parametrize("case", EXPECTED["shares"], ids=lambda c: f"{c['top']} of {c['items']}")
def test_popular_share(case):
    assert impl.popular_share(case["top"], case["items"]) == pytest.approx(case["share"], abs=1e-4)


@pytest.mark.parametrize("case", EXPECTED["hit_rates"], ids=lambda c: c["name"])
def test_hit_rate_needed(case):
    assert impl.hit_rate_needed(case["per_second"], case["database"], case["target"]) == pytest.approx(case["hit_rate"])
