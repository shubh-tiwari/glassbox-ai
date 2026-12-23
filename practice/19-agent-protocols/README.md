# 19 · MCP and A2A

Two protocols connect agents to the world. **MCP** connects an agent to tools and data. **A2A** connects it to other agents. Here you write a small version of both, with no library, so that nothing stays hidden.

It covers the core of MCP 2026-07-28 and A2A 1.0. Older tutorials differ: MCP no longer starts with an `initialize` handshake, and A2A renamed all of its methods.

## Part 1: an MCP server

Fill in `McpServer.check` and `McpServer.handle` in `starter.py`. The server keeps no state, so every request must carry its version.

Two kinds of failure matter. If the request is wrong, that is a protocol error. If the tool ran and failed, that is a normal result with `isError: true`, because the model can read it and try again.

## Part 2: an MCP client

Fill in `call_tool`. It agrees on a version with the server, and keeps the two kinds of failure apart.

## Part 3: an A2A agent

Fill in `A2aAgent.handle` and `A2aAgent.send`. The other side sends a request in plain words and gets a task. The task can stop to ask a question, and it can finish only once.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Put the server behind HTTP and connect a real MCP client to it.
- Give your agent loop from exercise 05 its tools through `tools/list`.
- Ask a person before running any tool that changes something. Where does that check belong?

Specifications: [MCP](https://modelcontextprotocol.io/specification/2026-07-28) and [A2A](https://a2a-protocol.org/latest/specification/).
