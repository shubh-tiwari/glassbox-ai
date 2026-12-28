"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def network(rows=12, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(5, 8)), rng.normal(size=(8, 3)), rng.normal(size=(rows, 5)), rng.normal(size=(rows, 3))


@pytest.mark.parametrize(("rows", "copies"), [(12, 1), (12, 4), (12, 12), (13, 4), (7, 3)])
def test_copies_give_the_gradient_of_one_gpu(rows, copies):
    net = network(rows)
    for ours, alone in zip(impl.data_parallel_gradient(*net, copies), impl.gradient(*net), strict=True):
        np.testing.assert_allclose(ours, alone, atol=1e-12)


def test_each_copy_sees_only_its_own_rows(monkeypatch):
    seen = []
    real = impl.gradient
    monkeypatch.setattr(impl, "gradient", lambda w1, w2, x, y: seen.append(len(x)) or real(w1, w2, x, y))
    impl.data_parallel_gradient(*network(13), 4)
    assert sorted(seen) == [3, 3, 3, 4]


@pytest.mark.parametrize("case", EXPECTED["rings"], ids=lambda c: f"{len(c['start'])} GPUs")
def test_ring_sum(case):
    before = json.dumps(case["start"])
    after, sent = impl.ring_sum(case["start"])
    assert [list(v) for v in after] == case["end"]
    assert [list(s) for s in sent] == case["sent"]
    assert json.dumps(case["start"]) == before  # the input stays as it was


def test_ring_of_one_sends_nothing():
    after, sent = impl.ring_sum([[7]])
    assert [list(v) for v in after] == [[7]]
    assert list(sent) == []


@pytest.mark.parametrize("parts", [1, 2, 3, 8])
def test_cut_matrices_give_the_gradient_of_one_gpu(parts):
    net = network()
    for ours, alone in zip(impl.tensor_parallel_gradient(*net, parts), impl.gradient(*net), strict=True):
        np.testing.assert_allclose(ours, alone, atol=1e-12)


def test_cut_matrices_do_not_need_the_whole_network(monkeypatch):
    def never(*_):
        raise AssertionError("Here, no GPU has the whole matrices. Work with the parts.")

    monkeypatch.setattr(impl, "gradient", never)
    impl.tensor_parallel_gradient(*network(), 2)


def test_pipeline_by_hand():
    ahead, back, waiting = impl.pipeline_schedule(2, 2)
    assert [list(r) for r in ahead] == [[0, 1], [1, 2]]
    assert [list(r) for r in back] == [[5, 7], [3, 5]]
    assert waiting == pytest.approx(1 - 12 / 18)


@pytest.mark.parametrize(("stages", "pieces"), [(1, 5), (8, 1), (8, 4), (8, 32), (3, 7)])
def test_pipeline_waits_less_with_more_pieces(stages, pieces):
    # Known result for equal stages: the wait is (stages - 1) / (pieces + stages - 1).
    assert impl.pipeline_schedule(stages, pieces)[2] == pytest.approx((stages - 1) / (pieces + stages - 1), abs=1e-12)


def test_pipeline_with_other_times():
    ahead, back, waiting = impl.pipeline_schedule(3, 2, forward=2, backward=1)
    assert list(ahead[2]) == [4, 6]
    assert list(back[0]) == [10, 11]
    assert waiting == pytest.approx(1 - 18 / 36)


@pytest.mark.parametrize("case", EXPECTED["memory"], ids=lambda c: f"{c['copies']}x{c['matrix']}x{c['stages']} {c['sharding']}")
def test_parameter_bytes(case):
    case = dict(case)
    size = case.pop("bytes")
    assert impl.parameter_bytes(**case) == pytest.approx(size)


@pytest.mark.parametrize("case", EXPECTED["ring_seconds"], ids=lambda c: f"{c['n']} GPUs")
def test_ring_seconds(case):
    case = dict(case)
    seconds = case.pop("seconds")
    assert impl.ring_seconds(**case) == pytest.approx(seconds)


@pytest.mark.parametrize("case", EXPECTED["saves"], ids=lambda c: f"{c['gpus']} GPUs")
def test_save_plan(case):
    interval, lost = impl.save_plan(case["gpus"], case["save"])
    assert interval == pytest.approx(case["interval"])
    assert lost == pytest.approx(case["lost"])


def test_no_other_interval_loses_less():
    interval, lost = impl.save_plan(16_384, 0.1)
    failure = 50_000 / 16_384
    for other in (interval * 0.8, interval * 1.25):
        assert 0.1 / other + other / 2 / failure > lost
