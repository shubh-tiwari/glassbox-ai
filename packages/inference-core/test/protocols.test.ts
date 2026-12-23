import { describe, expect, it } from "vitest";
import { MCP_VERSION, RESTAURANT_CARD, protocolSteps, restaurantAgent, weatherServer, type A2aCase, type JsonObject, type McpCase, type Rpc } from "../src/index.js";

const text = (x: unknown) => JSON.stringify(x);
const find = (steps: ReturnType<typeof protocolSteps>, key: string) => steps.find((s) => s.key === key)!;

describe("MCP and A2A conversations", () => {
  it("every conversation has unique steps and ends with the person", () => {
    for (const m of ["works", "toolError", "unknownTool", "version", "header"] as McpCase[])
      for (const a of ["asks", "complete", "finished", "oldMethod"] as A2aCase[])
        for (const view of ["mcp", "a2a", "both"] as const) {
          const steps = protocolSteps(view, m, a);
          expect(new Set(steps.map((s) => s.key)).size).toBe(steps.length);
          expect(steps[0]!.from).toBe("user");
          expect(steps.at(-1)!.to).toBe("user");
        }
  });

  it("every MCP request carries its version in the header and the body", () => {
    for (const s of protocolSteps("mcp", "works", "asks").filter((x) => x.protocol === "MCP" && !x.reply)) {
      expect(s.headers!["MCP-Protocol-Version"]).toBe(MCP_VERSION);
      expect(text(s.body)).toContain(`"io.modelcontextprotocol/protocolVersion":"${MCP_VERSION}"`);
      expect(s.headers!["Mcp-Method"]).toBe((s.body as JsonObject)["method"]);
    }
  });

  it("each MCP fault gives its own error, and the conversation recovers", () => {
    const code = (c: McpCase, key: string) => find(protocolSteps("mcp", c, "asks"), key).label;
    expect(code("version", "version-reply")).toBe("error -32022");
    expect(code("header", "header-reply")).toBe("error -32020");
    expect(code("unknownTool", "call-bad-reply")).toBe("error -32602");
    expect(code("toolError", "call-bad-reply")).toBe("result, isError: true");
    for (const c of ["version", "header", "unknownTool", "toolError"] as const) expect(find(protocolSteps("mcp", c, "asks"), "call-reply").bad).toBeUndefined();
  });

  it("the server refuses a request without _meta", () => {
    const request: Rpc = { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} };
    expect(text(weatherServer(request, {}))).toContain("-32602");
  });

  it("A2A tasks wait for input, finish once, and never reopen", () => {
    const steps = protocolSteps("a2a", "works", "finished");
    expect(find(steps, "send-reply").label).toBe("task input required");
    expect(find(steps, "more-reply").label).toBe("task completed");
    expect(find(steps, "late-reply").label).toBe("error -32004");
    expect(find(protocolSteps("a2a", "works", "oldMethod"), "old-reply").label).toBe("error -32601");
    expect(find(protocolSteps("a2a", "works", "complete"), "send-reply").label).toBe("task completed");
  });

  it("needs the version header and knows its tasks", () => {
    const agent = restaurantAgent();
    const send = (extra: JsonObject, headers = { "A2A-Version": "1.0" } as Record<string, string>) => text(agent({ jsonrpc: "2.0", id: 1, method: "SendMessage", params: { message: { messageId: "m", role: "ROLE_USER", parts: [{ text: "hi" }], ...extra } } }, headers));
    expect(send({}, {})).toContain("-32009");
    expect(send({ taskId: "nope" })).toContain("-32001");
  });

  it("the agent card has every field that A2A 1.0 requires", () => {
    for (const field of ["name", "description", "supportedInterfaces", "version", "capabilities", "defaultInputModes", "defaultOutputModes", "skills"]) expect(RESTAURANT_CARD).toHaveProperty(field);
  });
});
