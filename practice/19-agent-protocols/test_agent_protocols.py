"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import os

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
NOW = "2026-07-28"


def forecast(city):
    if city != "Riverton":
        raise impl.ToolFailure(f"No city called {city}. Did you mean Riverton?")
    return "Dry, 21 °C"


SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def server():
    return impl.McpServer({"get_forecast": {"description": "Weather for a city", "inputSchema": SCHEMA, "run": forecast}})


def mcp(method, version=NOW, header=NOW, **params):
    request = {"jsonrpc": "2.0", "id": 7, "method": method, "params": {**params, "_meta": {impl.VERSION_KEY: version, impl.CAPABILITIES_KEY: {}}}}
    return server().handle(request, {"MCP-Protocol-Version": header})


def test_tools_are_listed_without_their_code():
    response = mcp("tools/list")
    assert response["id"] == 7
    assert response["result"]["tools"] == [{"name": "get_forecast", "description": "Weather for a city", "inputSchema": SCHEMA}]


def test_a_call_works():
    assert mcp("tools/call", name="get_forecast", arguments={"city": "Riverton"})["result"] == {
        "resultType": "complete",
        "content": [{"type": "text", "text": "Dry, 21 °C"}],
        "isError": False,
    }


def test_a_failing_tool_is_a_result_and_not_a_protocol_error():
    response = mcp("tools/call", name="get_forecast", arguments={"city": "Rivertown"})
    assert "error" not in response and response["result"]["isError"] is True
    assert "Did you mean Riverton?" in response["result"]["content"][0]["text"]


def test_protocol_errors():
    assert mcp("tools/call", name="get_weather", arguments={})["error"]["code"] == -32602
    assert mcp("tools/destroy")["error"]["code"] == -32601


def test_versions_are_checked_in_order():
    bare = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    assert server().check(bare, {"MCP-Protocol-Version": NOW})["error"]["code"] == -32602
    half = {**bare, "params": {"_meta": {impl.VERSION_KEY: NOW}}}
    assert server().check(half, {"MCP-Protocol-Version": NOW})["error"]["code"] == -32602
    assert mcp("tools/list", version="1999-01-01")["error"]["code"] == -32020
    refused = mcp("tools/list", version="1999-01-01", header="1999-01-01")["error"]
    assert refused["code"] == -32022 and refused["data"] == {"supported": [NOW], "requested": "1999-01-01"}


def test_client_agrees_on_a_version():
    seen = []

    def send(request, headers):
        seen.append((headers["MCP-Protocol-Version"], headers["Mcp-Name"]))
        return server().handle(request, headers)

    assert impl.call_tool(send, "get_forecast", {"city": "Riverton"}, ["2099-01-01", NOW]) == ("Dry, 21 °C", False)
    assert seen == [("2099-01-01", "get_forecast"), (NOW, "get_forecast")]


def test_client_separates_the_two_kinds_of_failure():
    text, failed = impl.call_tool(server().handle, "get_forecast", {"city": "X"}, [NOW])
    assert failed and "No city called X" in text
    with pytest.raises(RuntimeError):
        impl.call_tool(server().handle, "nope", {}, [NOW])
    with pytest.raises(RuntimeError):
        impl.call_tool(server().handle, "get_forecast", {"city": "Riverton"}, ["1999-01-01"])


def book(texts):
    words = " ".join(texts).split()
    people = next((w for w in words if w.isdigit()), None)
    return ("done", f"Table for {people}") if people else ("ask", "For how many people?")


def a2a(agent, method, headers=None, **params):
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return agent.handle(request, {"A2A-Version": "1.0"} if headers is None else headers)


def message(text, **extra):
    return {"messageId": "m", "role": "ROLE_USER", "parts": [{"text": text}], **extra}


def test_a_task_waits_for_input_and_then_finishes():
    agent = impl.A2aAgent(book)
    task = a2a(agent, "SendMessage", message=message("A table on Friday"))["result"]["task"]
    assert task["id"] == "task-1" and task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert task["status"]["message"]["role"] == "ROLE_AGENT"
    assert task["status"]["message"]["parts"] == [{"text": "For how many people?"}]
    task = a2a(agent, "SendMessage", message=message("4 please", taskId="task-1"))["result"]["task"]
    assert task["status"] == {"state": "TASK_STATE_COMPLETED"}
    assert task["artifacts"] == [{"artifactId": "result", "parts": [{"text": "Table for 4"}]}]


def test_finished_tasks_stay_finished():
    agent = impl.A2aAgent(book)
    a2a(agent, "SendMessage", message=message("Table for 2"))
    assert a2a(agent, "SendMessage", message=message("Make it 3", taskId="task-1"))["error"]["code"] == -32004
    assert a2a(agent, "CancelTask", id="task-1")["error"]["code"] == -32002
    assert a2a(agent, "GetTask", id="task-1")["result"]["status"]["state"] == "TASK_STATE_COMPLETED"


def test_tasks_are_separate():
    agent = impl.A2aAgent(book)
    a2a(agent, "SendMessage", message=message("Table for 2"))
    task = a2a(agent, "SendMessage", message=message("Another table"))["result"]["task"]
    assert task["id"] == "task-2" and task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert a2a(agent, "CancelTask", id="task-2")["result"]["status"]["state"] == "TASK_STATE_CANCELED"
    assert a2a(agent, "SendMessage", message=message("2", taskId="task-2"))["error"]["code"] == -32004


def test_a2a_errors():
    agent = impl.A2aAgent(book)
    assert a2a(agent, "GetTask", headers={}, id="task-1")["error"]["code"] == -32009
    assert a2a(agent, "GetTask", id="task-9")["error"]["code"] == -32001
    assert a2a(agent, "SendMessage", message=message("hi", taskId="task-9"))["error"]["code"] == -32001
    assert a2a(agent, "message/send", message=message("hi"))["error"]["code"] == -32601
