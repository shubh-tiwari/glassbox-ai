"""Charts and experiments for the notebook on the site. They run after the cells you write."""

# %% after: McpServer
# ### See it: what does a list of tools cost?
#
# The answer of your server to `tools/list`, with more and more tools of ordinary size. Everything in it usually goes
# to the model, before the user has said a word. A server with 50 tools sends about as much text as a chapter of a
# book. (Four symbols are counted as one token here, which is only a rule of thumb.)
import json

import matplotlib.pyplot as plt

latest = "2026-07-28"
example = {
    "description": "Find orders of a customer by name, date or state. Returns at most 20 orders, the newest first, with their number, state and total.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "customer": {"type": "string", "description": "Name or part of the name of the customer"},
            "since": {"type": "string", "description": "Only orders from this day on, like 2026-01-31"},
            "state": {"type": "string", "enum": ["open", "sent", "returned"], "description": "Only orders in this state"},
        },
        "required": ["customer"],
    },
    "run": lambda **_: "none",
}


def list_size(number):
    server = McpServer({f"find_orders_{i}": example for i in range(number)})
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {VERSION_KEY: latest, CAPABILITIES_KEY: {}}}}
    return len(json.dumps(server.handle(request, {"MCP-Protocol-Version": latest}))) / 4


numbers = [1, 10, 20, 30, 40, 50]
plt.plot(numbers, [list_size(n) for n in numbers], marker="o")
plt.ylim(bottom=0)
plt.title("Size of the answer to tools/list")
plt.xlabel("tools on the server")
plt.ylabel("tokens (estimate)")
plt.show()

# %% after: call_tool
# ### See it: who can talk to whom?
#
# Each row is a client and each column a server, with the versions they know. Your `call_tool` starts with its best
# version. If the server refuses, it says what it supports, and the second try works. Only where nothing is shared
# does the call fail. The dates of the two older versions are made up.
known = {"new only": ["2026-07-28"], "new and old": ["2026-07-28", "2026-01-01"], "old only": ["2026-01-01"], "very old": ["2025-01-01"]}
tries = []
for speaks in known.values():
    row = []
    for supports in known.values():
        server, sent = McpServer({"ping": {**example, "run": lambda: "pong"}}, supports), []
        try:
            call_tool(lambda request, headers: sent.append(1) or server.handle(request, headers), "ping", {}, speaks)
            row.append(len(sent))
        except RuntimeError:
            row.append(0)
    tries.append(row)

labels = {0: "no shared\nversion", 1: "works\nat once", 2: "works on\n2nd try"}
plt.imshow([[{0: 0.05, 1: 0.9, 2: 0.55}[t] for t in row] for row in tries], cmap="Blues", vmin=0, vmax=1.1, aspect="auto")
for y, row in enumerate(tries):
    for x, t in enumerate(row):
        plt.text(x, y, labels[t], ha="center", va="center", color="white" if t else "black", fontsize=9)
plt.xticks(range(4), list(known))
plt.yticks(range(4), list(known))
plt.xlabel("the server supports")
plt.ylabel("the client speaks")
plt.grid(False)
plt.show()

# %% after: A2aAgent
# ### See it: the life of a task
#
# Three tasks at your agent, which books trips. It asks until it knows the city and the day. The first task has
# everything at once. The second needs two more messages. The third one is cancelled while the agent still waits for
# an answer. Once a task is finished, it stays finished.
def book(texts):
    joined = " ".join(texts)
    if "Riverton" not in joined:
        return "ask", "Which city?"
    return ("done", "Booked") if "Monday" in joined else ("ask", "Which day?")


agent, headers = A2aAgent(book), {"A2A-Version": "1.0"}


def post(method, params):
    reply = agent.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, headers)["result"]
    return reply.get("task", reply)


def say(text, task=None):
    return post("SendMessage", {"message": {"messageId": "m", "role": "ROLE_USER", "parts": [{"text": text}], **({"taskId": task} if task else {})}})


states = ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED", "TASK_STATE_CANCELED"]
stories = [
    [lambda: say("Riverton on Monday")] + [lambda: post("GetTask", {"id": "task-1"})] * 3,
    [lambda: say("Book a trip"), lambda: say("To Riverton", "task-2"), lambda: say("On Monday", "task-2"), lambda: post("GetTask", {"id": "task-2"})],
    [lambda: say("A trip, please"), lambda: say("To the sea", "task-3"), lambda: post("CancelTask", {"id": "task-3"}), lambda: post("GetTask", {"id": "task-3"})],
]
for number, story in enumerate(stories):
    path = [states.index(step()["status"]["state"]) + 0.08 * (number - 1) for step in story]
    plt.plot(range(1, 5), path, marker="o", label=f"task {number + 1}")
plt.yticks(range(3), ["waits for an answer", "completed", "cancelled"])
plt.xticks(range(1, 5))
plt.ylim(-0.4, 2.4)
plt.title("State after each request")
plt.xlabel("request about this task")
plt.legend(loc="upper left")
plt.show()
