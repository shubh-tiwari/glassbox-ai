/**
 * A tiny MCP server and a tiny A2A agent, and the conversations a host has with them.
 *
 * Messages follow MCP 2026-07-28 (https://modelcontextprotocol.io/specification/2026-07-28) and
 * A2A 1.0 (https://a2a-protocol.org/latest/specification/). The weather server and the restaurant are invented.
 */
export const MCP_VERSION = "2026-07-28";
export const A2A_VERSION = "1.0";

export type Json = null | boolean | number | string | readonly Json[] | { readonly [key: string]: Json };
export type JsonObject = { readonly [key: string]: Json };
export type Headers = Readonly<Record<string, string>>;
export interface Rpc extends JsonObject {
  readonly jsonrpc: "2.0";
  readonly id: number;
  readonly method: string;
  readonly params: JsonObject;
}
const ok = (id: number, result: JsonObject): JsonObject => ({ jsonrpc: "2.0", id, result });
const fail = (id: number, code: number, message: string, data?: Json): JsonObject => ({ jsonrpc: "2.0", id, error: data === undefined ? { code, message } : { code, message, data } });
const isObject = (x: Json | undefined): x is JsonObject => typeof x === "object" && x !== null && !Array.isArray(x);

const VERSION_KEY = "io.modelcontextprotocol/protocolVersion";
const CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities";

/* ── MCP server ──────────────────────────────────────────────────────── */

const FORECAST_TOOL = {
  name: "get_forecast",
  description: "Get the forecast for a city on a given day",
  inputSchema: { type: "object", properties: { city: { type: "string" }, day: { type: "string" } }, required: ["city", "day"] },
} as const satisfies JsonObject;

export function weatherServer(request: Rpc, headers: Headers): JsonObject {
  const { id, method, params } = request;
  const meta = params["_meta"];
  const version = isObject(meta) ? meta[VERSION_KEY] : undefined;
  if (typeof version !== "string") return fail(id, -32602, `Missing ${VERSION_KEY}`);
  if (!isObject(meta) || !isObject(meta[CAPABILITIES_KEY])) return fail(id, -32602, `Missing ${CAPABILITIES_KEY}`);
  if (headers["MCP-Protocol-Version"] !== version) return fail(id, -32020, "MCP-Protocol-Version header does not match the request body");
  if (version !== MCP_VERSION) return fail(id, -32022, "Unsupported protocol version", { supported: [MCP_VERSION], requested: version });
  if (method === "server/discover")
    return ok(id, { resultType: "complete", supportedVersions: [MCP_VERSION], capabilities: { tools: {} }, instructions: "Weather forecasts for cities.", ttlMs: 3_600_000, cacheScope: "public" });
  if (method === "tools/list") return ok(id, { resultType: "complete", tools: [FORECAST_TOOL], ttlMs: 300_000, cacheScope: "public" });
  if (method !== "tools/call") return fail(id, -32601, `Method not found: ${method}`);
  if (params["name"] !== FORECAST_TOOL.name) return fail(id, -32602, `Unknown tool: ${String(params["name"])}`);
  const args = params["arguments"];
  const city = isObject(args) ? args["city"] : undefined;
  const found = city === "Riverton";
  const text = found ? "Friday in Riverton: dry, 21 °C, light wind." : `No city called “${String(city)}”. Did you mean “Riverton”?`;
  return ok(id, { resultType: "complete", content: [{ type: "text", text }], isError: !found });
}

/* ── A2A agent ───────────────────────────────────────────────────────── */

export const RESTAURANT_CARD = {
  name: "Riverside Restaurant",
  description: "Books, changes and cancels tables.",
  version: "3.2.0",
  supportedInterfaces: [{ url: "https://riverside.example/a2a", protocolBinding: "JSONRPC", protocolVersion: A2A_VERSION }],
  capabilities: { streaming: false, pushNotifications: false },
  defaultInputModes: ["text/plain"],
  defaultOutputModes: ["text/plain"],
  skills: [{ id: "book-table", name: "Book a table", description: "Books a table for a day, time and number of people.", tags: ["booking"] }],
} as const satisfies JsonObject;

type TaskState = "TASK_STATE_INPUT_REQUIRED" | "TASK_STATE_COMPLETED";

/** Keeps its tasks between messages, unlike the MCP server above. */
export function restaurantAgent(): (request: Rpc, headers: Headers) => JsonObject {
  const tasks = new Map<string, { state: TaskState; text: string }>();
  const people = (text: string) => /\b(two|three|four|five|six|\d+)\b(?!:)/i.exec(text.replace(/\d+:\d+/g, ""))?.[1]?.toLowerCase();
  return ({ id, method, params }, headers) => {
    if (headers["A2A-Version"] !== A2A_VERSION) return fail(id, -32009, "Version not supported");
    if (method !== "SendMessage") return fail(id, -32601, `Method not found: ${method}`);
    const message = params["message"];
    const parts = isObject(message) ? message["parts"] : undefined;
    if (!isObject(message) || !Array.isArray(parts)) return fail(id, -32602, "Invalid params");
    const text = parts.map((p) => (isObject(p) && typeof p["text"] === "string" ? p["text"] : "")).join(" ");
    let taskId = typeof message["taskId"] === "string" ? message["taskId"] : null;
    if (taskId === null) {
      taskId = `task-${tasks.size + 1}`;
      tasks.set(taskId, { state: "TASK_STATE_INPUT_REQUIRED", text: "" });
    }
    const task = tasks.get(taskId);
    if (!task) return fail(id, -32001, "Task not found");
    if (task.state === "TASK_STATE_COMPLETED") return fail(id, -32004, "This task is finished. Start a new one.");
    task.text = `${task.text} ${text}`.trim();
    const count = people(task.text);
    const base = { id: taskId, contextId: "ctx-1" };
    if (count === undefined)
      return ok(id, { task: { ...base, status: { state: task.state, message: { messageId: "reply-1", role: "ROLE_AGENT", parts: [{ text: "For how many people?" }] } } } });
    task.state = "TASK_STATE_COMPLETED";
    return ok(id, { task: { ...base, status: { state: task.state }, artifacts: [{ artifactId: "booking", name: "Booking", parts: [{ text: `Friday 19:00, terrace, ${count} people. Code R-581.` }] }] } });
  };
}

/* ── The conversations ───────────────────────────────────────────────── */

export type Actor = "user" | "agent" | "server" | "remote";
export type ProtocolView = "mcp" | "a2a" | "both";
export type McpCase = "works" | "toolError" | "unknownTool" | "version" | "header";
export type A2aCase = "asks" | "complete" | "finished" | "oldMethod";

export interface ProtocolStep {
  /** Unique within one conversation. */
  readonly key: string;
  readonly from: Actor;
  readonly to: Actor;
  readonly protocol: "MCP" | "A2A" | null;
  readonly label: string;
  readonly note: string;
  readonly headers?: Headers;
  readonly body?: Json;
  readonly reply?: boolean;
  readonly bad?: boolean;
}

const errorOf = (body: JsonObject): JsonObject | null => (isObject(body["error"]) ? body["error"] : null);

export function protocolSteps(view: ProtocolView, mcpCase: McpCase, a2aCase: A2aCase): ProtocolStep[] {
  const steps: ProtocolStep[] = [];
  const say = (key: string, from: Actor, to: Actor, label: string, note: string, body?: Json) => steps.push({ key, from, to, protocol: null, label, note, ...(body === undefined ? {} : { body }) });
  let id = 0;

  if (view !== "a2a") {
    say("ask", "user", "agent", view === "both" ? "A table, outside if dry?" : "Will Friday be dry?", view === "both" ? "“Book a table in Riverton for Friday at 19:00, outside if it stays dry.” The person talks to your agent. No protocol is involved yet." : "“Will it be dry in Riverton on Friday?” The person talks to your agent. No protocol is involved yet.");
    const mcp = (key: string, method: string, params: JsonObject, note: string, replyNote: (r: JsonObject) => string, version = MCP_VERSION, header = version) => {
      const request: Rpc = { jsonrpc: "2.0", id: ++id, method, params: { ...params, _meta: { [VERSION_KEY]: version, "io.modelcontextprotocol/clientInfo": { name: "YourAgent", version: "1.0.0" }, [CAPABILITIES_KEY]: {} } } };
      const headers: Headers = { "MCP-Protocol-Version": header, "Mcp-Method": method, ...(typeof params["name"] === "string" ? { "Mcp-Name": params["name"] } : {}), Accept: "application/json, text/event-stream", Authorization: "Bearer <token for this server only>" };
      const reply = weatherServer(request, headers);
      const error = errorOf(reply);
      const result = reply["result"];
      const bad = error !== null || (isObject(result) && result["isError"] === true);
      steps.push({ key, from: "agent", to: "server", protocol: "MCP", label: method === "tools/call" ? `tools/call ${String(params["name"])}` : method, note, headers, body: request });
      steps.push({ key: `${key}-reply`, from: "server", to: "agent", protocol: "MCP", label: error ? `error ${String(error["code"])}` : bad ? "result, isError: true" : "result", note: replyNote(reply), body: reply, reply: true, ...(bad ? { bad } : {}) });
    };
    const discover = "What can this server do, and which versions does it speak? This call is optional. Every request carries the version and the client's abilities in _meta, so there is no handshake and no session.";
    const discovered = "The server offers tools. It could also offer resources (data your app can load) and prompts (templates a person can pick). The answer can be cached for ttlMs.";
    if (mcpCase === "version") mcp("version", "server/discover", {}, "Suppose your agent is newer than the server, and asks in a version that the server does not know. (This date is made up.)", () => "The server refuses, and lists the versions it supports. Your agent picks one of them and tries again.", "2027-01-15");
    if (mcpCase === "header") mcp("header", "server/discover", {}, "The HTTP header says one version and the body another. Here an old proxy rewrote the header.", () => "The server must refuse. Otherwise a gateway that reads only headers could be tricked into letting something else through.", MCP_VERSION, "2025-11-25");
    mcp("discover", "server/discover", {}, discover, () => discovered);
    mcp("list", "tools/list", {}, "Which tools are there?", () => "Each tool has a name, a description and a JSON Schema for its input. The model will read this text, so a dishonest server could hide instructions in it. Only connect servers you trust.");
    say("pick", "agent", "agent", "model picks a tool", "Your agent gives the tool list to the model, which answers with a tool name and arguments. The model never sees JSON-RPC, headers or tokens. For a tool that changes something, ask the person first.", {
      tool: mcpCase === "unknownTool" ? "get_weather" : FORECAST_TOOL.name,
      arguments: { city: mcpCase === "toolError" ? "Rivertown" : "Riverton", day: "Friday" },
    });
    const call = (key: string, name: string, city: string) =>
      mcp(key, "tools/call", { name, arguments: { city, day: "Friday" } }, "Your agent, not the model, sends the call. The headers repeat the method and tool name, so a gateway can route or block it without reading the body.", (r) =>
        errorOf(r) ? "A protocol error: the request itself was wrong, because no such tool exists. Your agent's code should catch this." : isObject(r["result"]) && r["result"]["isError"] ? "The call was valid, but the tool failed. This is a normal result with isError: true, so give it to the model. The text tells it what to fix." : "The text goes back into the model's context as the tool result.",
      );
    if (mcpCase === "toolError") {
      call("call-bad", FORECAST_TOOL.name, "Rivertown");
      say("fix", "agent", "agent", "model corrects itself", "The model reads the error, sees the suggestion, and tries again with the right name.", { tool: FORECAST_TOOL.name, arguments: { city: "Riverton", day: "Friday" } });
    }
    if (mcpCase === "unknownTool") {
      call("call-bad", "get_weather", "Riverton");
      say("fix", "agent", "agent", "agent asks the model again", "Better still, check the name against the tool list before sending anything.", { tool: FORECAST_TOOL.name, arguments: { city: "Riverton", day: "Friday" } });
    }
    call("call", FORECAST_TOOL.name, "Riverton");
    if (view === "mcp") say("answer", "agent", "user", "Yes: dry and 21 °C.", "The model writes the answer from the tool result.");
  } else say("ask", "user", "agent", "A table on Friday?", "“Book a table outside for Friday at 19:00.” The person talks to your agent. The restaurant has an agent of its own, built by someone else.");

  if (view !== "mcp") {
    const agent = restaurantAgent();
    let messages = 0;
    const send = (key: string, text: string, note: string, replyNote: string, taskId?: string, method = "SendMessage") => {
      const request: Rpc = { jsonrpc: "2.0", id: ++id, method, params: { message: { messageId: `msg-${++messages}`, role: "ROLE_USER", ...(taskId ? { taskId } : {}), parts: [{ text }] } } };
      const headers: Headers = { "A2A-Version": A2A_VERSION, Authorization: "Bearer <token for the restaurant>" };
      const reply = agent(request, headers);
      const error = errorOf(reply);
      const result = reply["result"];
      const task = isObject(result) && isObject(result["task"]) ? result["task"] : null;
      const status = task && isObject(task["status"]) ? String(task["status"]["state"]) : "";
      steps.push({ key, from: "agent", to: "remote", protocol: "A2A", label: taskId ? `${method}, same task` : method, note, headers, body: request });
      steps.push({ key: `${key}-reply`, from: "remote", to: "agent", protocol: "A2A", label: error ? `error ${String(error["code"])}` : `task ${status.replace("TASK_STATE_", "").toLowerCase().replace("_", " ")}`, note: replyNote, body: reply, reply: true, ...(error ? { bad: true } : {}) });
    };
    steps.push({ key: "card", from: "agent", to: "remote", protocol: "A2A", label: "GET agent-card.json", note: "Every A2A agent publishes a card at a fixed address: /.well-known/agent-card.json. Reading it is an ordinary web request, not JSON-RPC." });
    steps.push({ key: "card-reply", from: "remote", to: "agent", protocol: "A2A", label: "agent card", note: "The card says who the agent is, what it can do, where to reach it and which version it speaks. It lists skills, not tools: you say what you want, and the agent decides how.", body: RESTAURANT_CARD, reply: true });
    if (a2aCase === "oldMethod") send("old", "A table outside on Friday at 19:00, please.", "This is how A2A 0.3 named the method. Many examples online still use it.", "Version 1.0 renamed every method, so this agent does not know it. The version header exists to make such mix-ups visible.", undefined, "message/send");
    const full = a2aCase === "complete";
    const done = "The task is completed. The result is an artifact, which is the thing you asked for, kept apart from the chat about it.";
    send("send", full ? "A table outside on Friday at 19:00 for four people, please." : "A table outside on Friday at 19:00, please.", "Your agent writes to the other agent in plain words, as a colleague would.", full ? done : "The agent opened a task and gave it an id. It needs something from you, so the task waits. That can last for seconds or for days.");
    if (!full) {
      say("relay", "agent", "user", "For how many people?", "Your agent can answer by itself if it knows. Here it asks the person.");
      say("four", "user", "agent", "Four", "Meanwhile the restaurant's agent keeps the task open.");
      send("more", "Four people.", "The same taskId continues the same task, so nothing has to be repeated.", done, "task-1");
    }
    if (a2aCase === "finished") send("late", "Make it five.", "The booking is finished, but your agent writes to the same task again.", "Finished tasks never reopen. Start a new task in the same context (contextId) and refer to the booking.", "task-1");
    say("answer", "agent", "user", "Booked. Code R-581.", view === "both" ? "One request used both protocols: MCP to use a tool, A2A to work with another agent." : "You never saw how the restaurant did it. It may use its own model, tools and MCP servers. That is on purpose: agents share results, not their insides.");
  }
  return steps;
}
