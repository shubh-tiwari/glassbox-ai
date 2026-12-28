import { describe, expect, it } from "vitest";
import raw from "../../../practice/48-agent-teams/expected.json";
import { JOB_PARTS, longestChain, needsOf, runTeam, shareOut, tallyTeam, TEAM_SIZES, type JobKind, type TeamDesign } from "../src/index.js";

const PLAIN: TeamDesign = { workers: 4, cut: "topic", brief: "clear", report: "summary", check: false };
const GOOD: TeamDesign = { ...PLAIN, check: true };
const OPEN: TeamDesign = { workers: 4, cut: "step", brief: "line", report: "all", check: false };
const ALL = Array.from({ length: JOB_PARTS }, (_, p) => p);
const KINDS: JobKind[] = ["search", "report", "change"];

const secondsOf = (seed: number) => {
  const spans = runTeam({ ...PLAIN, workers: 0 }, "search", seed).spans.filter((s) => s.act === "work");
  return ALL.map((p) => spans.find((s) => s.part === p)!).map((s) => Math.round(s.to - s.from));
};

describe("practice/48-agent-teams/expected.json matches inference-core", () => {
  it("chains", () => {
    for (const job of raw.jobs) {
      const kind = job.kind as JobKind;
      expect(job.seconds).toEqual(secondsOf(job.seed));
      expect(job.needs).toEqual(ALL.map((p) => needsOf(kind, p)));
      expect(job.chain).toBe(longestChain(kind, job.seconds));
    }
  });
  it("shares", () => {
    for (const { workers, topics } of raw.shares) expect(shareOut(workers, "topic").map((parts) => parts.filter((p) => p % 3 === 0).map((p) => p / 3))).toEqual(topics);
  });
  it("tokens", () => {
    for (const { workers, tokens } of raw.tokens) expect(runTeam({ ...PLAIN, workers }, "search", 1).tokens).toBe(tokens);
  });
});

describe("a team at work", () => {
  it("shares out every part once", () => {
    for (const cut of ["topic", "step"] as const)
      for (const n of TEAM_SIZES.slice(1)) {
        const share = shareOut(n, cut);
        expect(share).toHaveLength(n);
        expect(share.flat().sort((a, b) => a - b)).toEqual(ALL);
        expect(share.every((s) => s.length > 0)).toBe(true);
      }
    expect(shareOut(3, "step").map((s) => new Set(s.map((p) => p % 3)).size)).toEqual([1, 1, 1]);
  });
  it("never does two things at once, and waits for what a part needs", () => {
    for (const kind of KINDS)
      for (const workers of [2, 6, 24])
        for (const cut of ["topic", "step"] as const) {
          const run = runTeam({ ...OPEN, workers, cut, check: true }, kind, 3);
          for (let a = 0; a <= workers; a++) {
            const own = run.spans.filter((s) => s.agent === a);
            for (let i = 1; i < own.length; i++) {
              expect(own[i]!.from).toBeGreaterThanOrEqual(own[i - 1]!.to - 1e-9);
              expect(own[i]!.context).toBeGreaterThanOrEqual(own[i - 1]!.context);
            }
          }
          const first = ALL.map((p) => run.spans.find((s) => s.act === "work" && !s.again && (s.instead ?? s.part) === p)!);
          for (const p of ALL) for (const q of needsOf(kind, p)) expect(first[p]!.from).toBeGreaterThanOrEqual(first[q]!.to - 1e-9);
          for (const m of run.messages) expect(m.read).toBeGreaterThan(m.sent);
          expect(run.seconds).toBeGreaterThan(run.chain);
        }
  });
  it("counts every token that enters a context, and nothing else", () => {
    const run = runTeam(OPEN, "report", 2);
    const last = ALL.slice(0, 5).map((a) => run.spans.filter((s) => s.agent === a).at(-1)!.context);
    expect(run.tokens).toBe(last.reduce((a, b) => a + b, 0));
    expect(run.fullest).toBe(Math.max(...last));
  });
  it("closes every gap when the lead checks", () => {
    for (let seed = 0; seed < 10; seed++) {
      const run = runTeam({ ...OPEN, check: true }, "report", seed);
      expect(run.first).toContain("missing");
      expect(run.result).not.toContain("missing");
    }
  });
});

describe("what the lesson says", () => {
  const say = (kind: JobKind, patch: Partial<TeamDesign>) => {
    const t = tallyTeam({ ...PLAIN, ...patch }, kind);
    return `${t.minutes.toFixed(1)} ${Math.round(t.tokens / 1000)}k ${Math.round(t.right * 100)}% ${Math.round(t.fullest / 1000)}k`;
  };
  it("1: independent parts", () => expect([say("search", { workers: 0 }), say("search", {})]).toEqual(["37.3 159k 94% 159k", "12.9 230k 92% 51k"]));
  it("2: one change", () => expect([say("change", { workers: 0 }), say("change", {})]).toEqual(["37.3 159k 94% 159k", "41.1 233k 81% 52k"]));
  it("3: where to cut", () => expect([say("report", { cut: "step" }), say("report", {})]).toEqual(["17.1 235k 78% 52k", "12.9 230k 90% 51k"]));
  it("4: what to say", () => expect([say("search", { brief: "line" }), say("search", { brief: "everything", report: "all" })]).toEqual(["12.2 224k 71% 50k", "11.9 409k 85% 161k"]));
  it("5: team size", () => expect([8, 12, 24].map((workers) => say("search", { workers }))).toEqual(["9.0 284k 92% 32k", "8.4 339k 92% 34k", "9.9 502k 92% 43k"]));
  it("six workers are hardly faster than four", () => {
    const [four, six] = [4, 6].map((workers) => tallyTeam({ ...PLAIN, workers }, "report").minutes);
    expect(four! - six!).toBeLessThan(0.5);
  });
});

describe("the challenge", () => {
  const met = (d: TeamDesign, seed = 1) => {
    const t = tallyTeam(d, "report", 60, seed);
    return [t.minutes <= 18, t.tokens <= 265_000, t.right >= 0.96, t.fullest <= 70_000].filter(Boolean).length;
  };
  it("is met, also on other jobs", () => expect([1, 1001, 2001, 3001].map((s) => met(GOOD, s))).toEqual([4, 4, 4, 4]));
  it("opens with one goal met", () => expect(met(OPEN)).toBe(1));
  it.each([{ workers: 0 }, { workers: 2 }, { workers: 3 }, { workers: 6 }, { workers: 8 }, { workers: 12 }, { workers: 24 }, { cut: "step" }, { brief: "line" }, { brief: "everything" }, { report: "all" }, { check: false }] as Partial<TeamDesign>[])("fails with %o", (patch) =>
    expect([1, 1001].map((s) => met({ ...GOOD, ...patch }, s) < 4)).toEqual([true, true]),
  );
});
