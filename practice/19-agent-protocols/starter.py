"""A small MCP server and client, and a small A2A agent.

Fill in every TODO, then run pytest. Requests and responses are dicts, exactly as they would look in JSON.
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
        # TODO 1. Read the version from params._meta, then check the three rules in order.
        raise NotImplementedError("check")

    def handle(self, request, headers):
        """Answer one request. No state is kept between requests.

        tools/list: {"resultType": "complete", "tools": [{"name", "description", "inputSchema"}, ...]}
        tools/call: run the tool with params.arguments, then
            {"resultType": "complete", "content": [{"type": "text", "text": ...}], "isError": False}
            If it raises ToolFailure, send its message as the text with "isError": True.
            An unknown tool is a protocol error: -32602
        any other method: -32601
        """
        # TODO 2. Return the error from self.check, if there is one.
        # TODO 3. Answer tools/list. Do not send "run".
        # TODO 4. Answer tools/call, and catch ToolFailure.
        raise NotImplementedError("handle")


def call_tool(send, name, arguments, versions):
    """Call a tool as a client. Returns (text, failed), both of which the model should see.

    send(request, headers) returns the response. versions lists what we speak, best first.
    Put VERSION_KEY and CAPABILITIES_KEY (we have none: {}) in params._meta, and the version, the method and the
    tool name in the headers MCP-Protocol-Version, Mcp-Method and Mcp-Name. Start with the best version. On error -32022, retry once with our best version that the server supports.
    Raise RuntimeError for any other error, or if no version fits: those are for the programmer, not the model.
    """
    # TODO 5. Send tools/call with the version in both places.
    # TODO 6. On -32022, choose a version from error.data.supported and try once more.
    # TODO 7. Raise RuntimeError on any other error, else return the text and isError.
    raise NotImplementedError("call_tool")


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
        # TODO 8. Check the version header, then answer the three methods.
        raise NotImplementedError("handle")

    def send(self, request, message):
        """Start a task, or continue the one in message["taskId"]. Returns {"task": task} as the result.

        New tasks get the ids "task-1", "task-2", ... An unknown taskId is -32001; a finished task is -32004.
        Add the message's text parts to the task's texts and call work with all of them.
        "ask":  status {"state": "TASK_STATE_INPUT_REQUIRED",
                        "message": {"messageId": ..., "role": "ROLE_AGENT", "parts": [{"text": question}]}}
        "done": status {"state": "TASK_STATE_COMPLETED"} and
                artifacts [{"artifactId": "result", "parts": [{"text": result}]}]
        """
        # TODO 9. Find or create the task, and refuse unknown and finished ones.
        # TODO 10. Add the texts, call self.work, and update the status.
        raise NotImplementedError("send")
