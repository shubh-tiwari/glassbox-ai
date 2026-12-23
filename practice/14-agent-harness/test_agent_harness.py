"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import os
import time

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))


def no_sleep(_):
    pass


def flaky(failures):
    """A tool that raises `failures` times, then works. Counts its calls."""

    def tool():
        tool.calls += 1
        if tool.calls <= failures:
            raise ConnectionError("try again")
        return "ok"

    tool.calls = 0
    return tool


def scripted(*actions):
    """A model that plays back a list of actions, one for each action already in the messages."""

    def model(messages):
        model.seen.append(list(messages))
        return actions[sum(m["role"] == "assistant" for m in messages)]

    model.seen = []
    return model


def use(name, **args):
    return {"tool": name, "args": args}


@pytest.fixture
def store(tmp_path):
    return impl.FileStore(tmp_path / "run.json")


def test_a_failing_tool_is_retried_with_growing_waits():
    tool, waits = flaky(3), []
    assert impl.call_tool(tool, {}, 3, 5, waits.append) == "ok"
    assert tool.calls == 4 and waits == [1, 2, 4]


def test_retries_run_out():
    tool, waits = flaky(10), []
    with pytest.raises(impl.ToolFailed):
        impl.call_tool(tool, {}, 2, 5, waits.append)
    assert tool.calls == 3 and waits == [1, 2]


def test_a_hanging_tool_is_given_up_on():
    started = time.monotonic()
    with pytest.raises(impl.ToolFailed):
        impl.call_tool(lambda: time.sleep(1), {}, 0, 0.05, no_sleep)
    assert time.monotonic() - started < 0.8


def test_is_repeating():
    def history(*actions):
        return [m for a in actions for m in ({"role": "assistant", "content": a}, {"role": "tool", "content": "same"})]

    a, b = use("search", q="x"), use("search", q="y")
    assert impl.is_repeating(history(b, a, a, a), 3)
    assert not impl.is_repeating(history(a, a, b, a), 3)
    assert not impl.is_repeating(history(a, a), 3)


def test_compact_keeps_the_task_and_the_latest_messages():
    messages = [{"role": "user", "content": "task"}] + [{"role": "tool", "content": f"{i}" * 100} for i in range(6)]
    short = impl.compact(messages, 300, 2, lambda middle: f"{len(middle)} messages")
    assert short == [messages[0], {"role": "summary", "content": "4 messages"}, *messages[-2:]]


def test_compact_leaves_short_histories_alone():
    messages = [{"role": "user", "content": "task"}, {"role": "tool", "content": "x" * 50}]
    assert impl.compact(messages, 300, 1, lambda _: "summary") == messages
    assert impl.compact(messages, 10, 1, lambda _: "summary") == messages  # nothing lies between


def test_a_run_from_start_to_finish(store):
    model = scripted(use("add", a=2, b=3), {"final": "5"})
    result = impl.run_agent(model, {"add": lambda a, b: a + b}, "What is 2 + 3?", store, sleep=no_sleep)
    assert result == {"status": "done", "answer": "5", "turns": 2}
    assert [m["role"] for m in model.seen[1]] == ["user", "assistant", "tool"]
    assert model.seen[1][2]["content"] == 5


def test_a_run_stops_at_the_turn_limit(store):
    result = impl.run_agent(lambda _: use("look"), {"look": lambda: "nothing"}, "Find it", store, max_turns=7, sleep=no_sleep)
    assert result == {"status": "turn_limit", "answer": None, "turns": 7}


def test_a_broken_tool_ends_the_run(store):
    result = impl.run_agent(scripted(use("t")), {"t": flaky(99)}, "Go", store, retries=1, sleep=no_sleep)
    assert result["status"] == "tool_failed"


def test_a_repeating_model_is_told_to_change_course(store):
    def model(messages):
        told = any(m["role"] == "user" for m in messages[1:])
        return {"final": "changed course"} if told else use("look")

    result = impl.run_agent(model, {"look": lambda: "nothing"}, "Find it", store, sleep=no_sleep)
    assert result == {"status": "done", "answer": "changed course", "turns": 4}


@pytest.mark.parametrize("allowed", [True, False])
def test_a_person_decides_on_risky_actions(store, allowed):
    deleted, asked = [], []

    def approve(action):
        asked.append(action["tool"])
        return allowed

    tools = {"read": lambda: "text", "delete": lambda path: deleted.append(path)}
    model = scripted(use("read"), use("delete", path="/data"), {"final": "ok"})
    result = impl.run_agent(model, tools, "Clean up", store, risky={"delete"}, approve=approve, sleep=no_sleep)
    assert result["status"] == "done"
    assert asked == ["delete"]
    assert deleted == (["/data"] if allowed else [])


def test_risky_actions_are_refused_when_there_is_nobody_to_ask(store):
    deleted = []
    impl.run_agent(scripted(use("delete"), {"final": "ok"}), {"delete": lambda: deleted.append(1)}, "Go", store, risky={"delete"}, sleep=no_sleep)
    assert deleted == []


def test_a_run_continues_after_a_crash(store):
    steps, crash = [], [True]

    def model(messages):
        done = sum(m["role"] == "assistant" for m in messages)
        if done == 2 and crash:
            crash.pop()
            raise KeyboardInterrupt  # the process dies here
        return {"final": "finished"} if done == 4 else use("step", n=done)

    tools = {"step": lambda n: steps.append(n)}
    with pytest.raises(KeyboardInterrupt):
        impl.run_agent(model, tools, "Four steps", store, sleep=no_sleep)
    result = impl.run_agent(model, tools, "Four steps", store, sleep=no_sleep)
    assert result == {"status": "done", "answer": "finished", "turns": 3}
    assert steps == [0, 1, 2, 3]  # nothing was done twice
