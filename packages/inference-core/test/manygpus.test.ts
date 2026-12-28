import { describe, expect, it } from "vitest";
import raw from "../../../practice/42-many-gpus/expected.json";
import { bestSaveInterval, CLUSTER, clusterLinks, hoursToFailure, judgeCluster, lostShare, machineOf, ringSeconds, ringSum, runCluster, type ClusterDesign, type Sharding } from "../src/index.js";

const OPEN: ClusterDesign = { model: "70B", copies: 4, matrix: 1, stages: 8, pieces: 4, sharding: "none", recompute: false, neighbours: "matrix" };
const SINGLE: ClusterDesign = { ...OPEN, model: "3B", copies: 1, stages: 1, pieces: 64 };
const EIGHT: ClusterDesign = { ...SINGLE, model: "8B", copies: 8, pieces: 8 };
const MIXED: ClusterDesign = { ...OPEN, matrix: 8, stages: 1, pieces: 16, sharding: "optimizer" };
const GOOD: ClusterDesign = { ...MIXED, stages: 2 };
const LESSON: ClusterDesign[] = [
  SINGLE,
  { ...SINGLE, copies: 8, pieces: 8 },
  { ...SINGLE, copies: 64 },
  EIGHT,
  { ...EIGHT, copies: 1, matrix: 8 },
  { ...EIGHT, copies: 1, matrix: 16 },
  { ...EIGHT, copies: 1, stages: 8, pieces: 1 },
  { ...EIGHT, copies: 1, stages: 8, pieces: 4 },
  { ...EIGHT, copies: 1, stages: 8, pieces: 64 },
  { ...EIGHT, sharding: "optimizer" },
  { ...EIGHT, sharding: "all" },
  { ...EIGHT, sharding: "all", recompute: true },
  MIXED,
  { ...MIXED, neighbours: "data" },
];
const gb = (d: ClusterDesign) => (runCluster(d).memory.total / 1e9).toFixed(1);
const faster = (d: ClusterDesign) => runCluster(d).speedup.toFixed(1);

describe("practice/42-many-gpus/expected.json matches inference-core", () => {
  it("rings", () =>
    raw.rings.forEach((r) => {
      const steps = ringSum(r.start);
      expect(steps.at(-1)!.values).toEqual(r.end);
      expect(steps.slice(1).map((s) => s.sent)).toEqual(r.sent);
    }));
  it("memory", () =>
    raw.memory.forEach((m) => {
      const { memory } = runCluster({ ...OPEN, copies: m.copies, matrix: m.matrix, stages: m.stages, sharding: m.sharding as Sharding });
      // On the page, two layers of collected weights are at hand as well.
      const atHand = m.sharding === "all" ? (2 * 2 * m.params) / 80 / m.matrix : 0;
      expect((memory.weights + memory.gradients + memory.optimizer - atHand) / m.bytes).toBeCloseTo(1, 9);
    }));
  it("seconds and saves", () => {
    raw.ring_seconds.forEach((r) => expect(ringSeconds(r.size, r.n, r)).toBeCloseTo(r.seconds, 12));
    raw.saves.forEach((s) => {
      const failure = hoursToFailure(s.gpus);
      expect(bestSaveInterval(s.save, failure)).toBeCloseTo(s.interval, 9);
      expect(lostShare(s.interval, s.save, failure)).toBeCloseTo(s.lost, 9);
    });
  });
});

describe("the simulation", () => {
  const designs = [OPEN, GOOD, ...LESSON, { ...GOOD, sharding: "all" as const, recompute: true }, { ...OPEN, stages: 16, pieces: 16 }];
  it("never lets a GPU do two things at once, and adds up all time", () => {
    for (const d of designs) {
      const run = runCluster(d);
      for (let s = 0; s < d.stages; s++) {
        const mine = run.work.filter((w) => w.stage === s);
        mine.forEach((w, i) => i && expect(w.from).toBeGreaterThanOrEqual(mine[i - 1]!.to - 1e-9));
        expect(mine.at(-1)!.to).toBeLessThanOrEqual(run.seconds + 1e-9);
      }
      const { useful, again, sending, waiting } = run.share;
      expect(useful + again + sending + waiting).toBeCloseTo(1, 9);
    }
  });
  it("starts a piece only after it has arrived", () => {
    for (const d of designs) {
      const { work, pieces } = runCluster(d);
      const find = (kind: string, stage: number, piece: number) => work.find((w) => w.kind === kind && w.stage === stage && w.piece === piece)!;
      for (let p = 0; p < pieces; p++)
        for (let s = 0; s + 1 < d.stages; s++) {
          expect(find("forward", s + 1, p).from).toBeGreaterThanOrEqual(find("forward", s, p).to);
          expect(find("backward", s, p).from).toBeGreaterThanOrEqual(find("backward", s + 1, p).to);
        }
      expect(work.filter((w) => w.kind === "forward")).toHaveLength(pieces * d.stages);
      expect(work.filter((w) => w.kind === "backward")).toHaveLength(pieces * d.stages);
    }
  });
  it("one GPU only computes", () => expect(runCluster(SINGLE).seconds).toBeCloseTo((6 * 3e9 * 64 * 4096) / CLUSTER.speed, 9));
  it("waits as the formula says when sending is almost free", () => {
    for (const pieces of [1, 8, 64]) expect(runCluster({ ...EIGHT, copies: 1, stages: 8, pieces }).share.waiting).toBeCloseTo(7 / (pieces + 7), pieces === 8 ? 1 : 2);
  });
  it("seats the GPUs in machines of 8", () => {
    const seats = new Map<number, number>();
    for (let c = 0; c < 4; c++) for (let s = 0; s < 2; s++) for (let p = 0; p < 8; p++) seats.set(machineOf(GOOD, c, s, p), (seats.get(machineOf(GOOD, c, s, p)) ?? 0) + 1);
    expect([...seats.values()]).toEqual(Array(8).fill(8));
    const far = (d: ClusterDesign) => [clusterLinks(d).matrix, clusterLinks(d).copies].map((l) => l.rate === CLUSTER.far.rate);
    expect(far(MIXED)).toEqual([false, true]);
    expect(far({ ...MIXED, neighbours: "data" })).toEqual([true, false]);
    expect(far({ ...MIXED, matrix: 2, neighbours: "data" })).toEqual([false, false]);
  });
});

describe("what the lesson says", () => {
  it("step 1", () => expect(LESSON.slice(0, 3).map(faster)).toEqual(["1.0", "7.9", "27.9"]));
  it("step 2", () => {
    expect(LESSON.slice(3, 5).map(gb)).toEqual(["146.3", "34.3"]);
    expect(LESSON.slice(4, 6).map(faster)).toEqual(["6.0", "2.4"]);
  });
  it("step 3", () => expect(LESSON.slice(6, 9).map((d) => Math.round(runCluster(d).share.waiting * 100))).toEqual([88, 64, 10]));
  it("step 4", () => {
    expect([EIGHT, ...LESSON.slice(9, 12)].map(gb)).toEqual(["146.3", "62.3", "35.3", "18.6"]);
    expect([EIGHT, ...LESSON.slice(9, 12)].map(faster)).toEqual(["7.9", "7.9", "6.6", "5.2"]);
  });
  it("step 5", () => {
    const runs = LESSON.slice(12).map(runCluster);
    expect(runs.map((r) => [r.gpus, r.seconds.toFixed(1), Math.round(r.share.sending * 100)])).toEqual([
      [32, "11.0", 22],
      [32, "22.1", 61],
    ]);
  });
});

describe("the challenge", () => {
  const met = (d: ClusterDesign) => judgeCluster(d).met.filter(Boolean).length;
  it("starts with one goal met, and no lesson step solves it or comes within one goal", () => {
    expect(met(OPEN)).toBe(1);
    for (const d of LESSON) expect(met(d), JSON.stringify(d)).toBeLessThanOrEqual(2);
  });
  it("can be met", () => {
    expect(met(GOOD)).toBe(4);
    expect(met({ ...GOOD, copies: 2, stages: 4, pieces: 32 })).toBe(4);
  });
  it.each([{ copies: 2 }, { copies: 8 }, { matrix: 4 }, { matrix: 16 }, { stages: 1 }, { stages: 4 }, { pieces: 8 }, { pieces: 4 }, { sharding: "none" }, { sharding: "all" }, { recompute: true }, { neighbours: "data" }] as Partial<ClusterDesign>[])("fails with %o", (patch) => expect(met({ ...GOOD, ...patch })).toBeLessThan(4));
  it("with 64 GPUs and the optimizer shared out, needs matrices cut over exactly one machine", () => {
    const winners = new Set<number>();
    const ups = [1, 2, 4, 8, 16];
    for (const copies of ups) for (const matrix of ups) for (const stages of ups) if (copies * matrix * stages === 64) for (const pieces of [4, 8, 16, 32, 64]) if (pieces * copies <= 64) if (met({ ...GOOD, copies, matrix, stages, pieces }) === 4) winners.add(matrix);
    expect([...winners]).toEqual([8]);
  });
});
