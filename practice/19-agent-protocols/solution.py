"""A small MCP server and client, and a small A2A agent.

Reference answer. Requests and responses are dicts, exactly as they would look in JSON.
"""

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"


def ok(request, result):
    """A JSON-RPC success. Written for you."""
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}


def error(request, code, message, data=None):
    """A JSON-RPC error. Written for you."""
    body = {"code": code, "message": message}
    if data is not None:
        body["data"] = data
    return {"jsonrpc": "2.0", "id": request["id"], "error": body}


class ToolFailure(Exception):
    """A tool raises this when it ran but could not do the job."""


class McpServer:
    def __init__(self, tools, versions=("2026-07-28",)):
        """tools: dict from name to {"description", "inputSchema", "run"}, where run takes the arguments."""
        self.tools, self.versions = tools, list(versions)

    def check(self, request, headers):
        """Return an error response if the request must be refused, else None. In this order:

        1. params._meta lacks VERSION_KEY or CAPABILITIES_KEY: -32602
        2. the header "MCP-Protocol-Version" differs from it: -32020
        3. we do not support that version: -32022, with data {"supported": [...], "requested": ...}
        """
        meta = request.get("params", {}).get("_meta", {})
        for key in (VERSION_KEY, CAPABILITIES_KEY):
            if key not in meta:
                return error(request, -32602, f"Missing {key}")
        version = meta[VERSION_KEY]
        if headers.get("MCP-Protocol-Version") != version:
            return error(request, -32020, "Header does not match body")
        if version not in self.versions:
            return error(request, -32022, "Unsupported protocol version", {"supported": self.versions, "requested": version})
        return None

    def handle(self, request, headers):
        """Answer one request. No state is kept between requests.

        tools/list: {"resultType": "complete", "tools": [{"name", "description", "inputSchema"}, ...]}
        tools/call: run the tool with params.arguments, then
            {"resultType": "complete", "content": [{"type": "text", "text": ...}], "isError": False}
            If it raises ToolFailure, send its message as the text with "isError": True.
            An unknown tool is a protocol error: -32602
        any other method: -32601
        """
        refused = self.check(request, headers)
        if refused:
            return refused
        params = request["params"]
        if request["method"] == "tools/list":
            tools = [{"name": n, "description": t["description"], "inputSchema": t["inputSchema"]} for n, t in self.tools.items()]
            return ok(request, {"resultType": "complete", "tools": tools})
        if request["method"] != "tools/call":
            return error(request, -32601, f"Method not found: {request['method']}")
        if params["name"] not in self.tools:
            return error(request, -32602, f"Unknown tool: {params['name']}")
        try:
            text, failed = self.tools[params["name"]]["run"](**params.get("arguments", {})), False
        except ToolFailure as problem:
            text, failed = str(problem), True
        return ok(request, {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": failed})


def call_tool(send, name, arguments, versions):
    """Call a tool as a client. Returns (text, failed), both of which the model should see.

    send(request, headers) returns the response. versions lists what we speak, best first.
    Put VERSION_KEY and CAPABILITIES_KEY (we have none: {}) in params._meta, and the version, the method and the
    tool name in the headers MCP-Protocol-Version, Mcp-Method and Mcp-Name. Start with the best version. On error -32022, retry once with our best version that the server supports.
    Raise RuntimeError for any other error, or if no version fits: those are for the programmer, not the model.
    """

    def attempt(version):
        meta = {VERSION_KEY: version, CAPABILITIES_KEY: {}}
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments, "_meta": meta}}
        return send(request, {"MCP-Protocol-Version": version, "Mcp-Method": "tools/call", "Mcp-Name": name})

    response = attempt(versions[0])
    if response.get("error", {}).get("code") == -32022:
        shared = [v for v in versions if v in response["error"]["data"]["supported"]]
        if shared:
            response = attempt(shared[0])
    if "error" in response:
        raise RuntimeError(response["error"]["message"])
    result = response["result"]
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text"), result["isError"]


class A2aAgent:
    """An agent that works on tasks. Unlike the MCP server, it remembers them."""

    FINISHED = {"TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"}

    def __init__(self, work):
        """work(texts) gets every text sent to the task so far. It returns ("done", result) or ("ask", question)."""
        self.work = work
        self.tasks = {}  # id -> the task, as it is sent
        self.texts = {}  # id -> list of texts

    def handle(self, request, headers):
        """Answer one request. Refuse any "A2A-Version" header but "1.0" with -32009.

        SendMessage: see send. GetTask: the task with params.id.
        CancelTask: set its state to TASK_STATE_CANCELED; if it is already finished, -32002.
        Both return the task itself. An unknown task is -32001, and any other method -32601.
        """
        if headers.get("A2A-Version") != "1.0":
            return error(request, -32009, "Version not supported")
        method, params = request["method"], request["params"]
        if method == "SendMessage":
            return self.send(request, params["message"])
        if method not in ("GetTask", "CancelTask"):
            return error(request, -32601, f"Method not found: {method}")
        task = self.tasks.get(params["id"])
        if task is None:
            return error(request, -32001, "Task not found")
        if method == "CancelTask":
            if task["status"]["state"] in self.FINISHED:
                return error(request, -32002, "Task cannot be canceled")
            task["status"] = {"state": "TASK_STATE_CANCELED"}
        return ok(request, task)

    def send(self, request, message):
        """Start a task, or continue the one in message["taskId"]. Returns {"task": task} as the result.

        New tasks get the ids "task-1", "task-2", ... An unknown taskId is -32001; a finished task is -32004.
        Add the message's text parts to the task's texts and call work with all of them.
        "ask":  status {"state": "TASK_STATE_INPUT_REQUIRED",
                        "message": {"messageId": ..., "role": "ROLE_AGENT", "parts": [{"text": question}]}}
        "done": status {"state": "TASK_STATE_COMPLETED"} and
                artifacts [{"artifactId": "result", "parts": [{"text": result}]}]
        """
        task_id = message.get("taskId")
        if task_id is None:
            task_id = f"task-{len(self.tasks) + 1}"
            self.tasks[task_id] = {"id": task_id, "status": {"state": "TASK_STATE_SUBMITTED"}}
            self.texts[task_id] = []
        elif task_id not in self.tasks:
            return error(request, -32001, "Task not found")
        task = self.tasks[task_id]
        if task["status"]["state"] in self.FINISHED:
            return error(request, -32004, "This task is finished")
        self.texts[task_id] += [part["text"] for part in message["parts"] if "text" in part]
        kind, text = self.work(self.texts[task_id])
        if kind == "ask":
            reply = {"messageId": f"{task_id}-{len(self.texts[task_id])}", "role": "ROLE_AGENT", "parts": [{"text": text}]}
            task["status"] = {"state": "TASK_STATE_INPUT_REQUIRED", "message": reply}
        else:
            task["status"] = {"state": "TASK_STATE_COMPLETED"}
            task["artifacts"] = [{"artifactId": "result", "parts": [{"text": text}]}]
        return ok(request, {"task": task})
