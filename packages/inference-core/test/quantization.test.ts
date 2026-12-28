import { describe, expect, it } from "vitest";
import raw from "../../../practice/30-quantization/expected.json";
import { answerMap, askNet, averageBits, calibrationPoints, changedShare, invertMatrix, levelGrid, MODEL_PRESETS, QUANT_NET, rightShare, roundForAnswers, roundNearest, spiralPoints, stepTime, storeNet, toLevel, trainQuantNet, transformerParams, valueGrids, type QuantDesign } from "../src/index.js";

const points = spiralPoints(300, 1);
const fresh = spiralPoints(600, 2);
const net = trainQuantNet(points, 5);
const before = answerMap(net);
const design = (patch: Partial<QuantDesign> = {}): QuantDesign => ({ bits: 4, sharing: "matrix", rounding: "nearest", keep: null, valueBits: 16, shifted: false, calibration: "typical", ...patch });
const changed = (patch: Partial<QuantDesign>) => {
  const stored = storeNet(net, design(patch), points);
  return Number((100 * changedShare(answerMap(stored.net, stored.grids), before)).toFixed(1));
};
const speed = (bits: number, batch = 1) => stepTime(MODEL_PRESETS["llama3-8b"], bits, batch).speed;

describe("practice/30-quantization/expected.json matches inference-core", () => {
  const layer = { inputs: raw.weights[0]!.length, units: raw.weights.length, weights: raw.weights.flat(), biases: raw.weights.map(() => 0) };
  it.each(raw.grids)("levels from $low to $high in $bits bits, shifted $shifted", (c) => {
    const grid = levelGrid(c.low, c.high, c.bits, c.shifted);
    expect(grid.step).toBeCloseTo(c.step, 12);
    expect([grid.zero, grid.top]).toEqual([c.zero, c.top]);
  });
  it.each(raw.rounded)("a matrix in $bits bits", (c) => {
    roundNearest(layer, c.bits, "unit").forEach((w, i) => expect(w).toBeCloseTo(c.nearest.flat()[i]!, 9));
    roundForAnswers(layer, c.bits, "unit", raw.examples).forEach((w, i) => expect(w).toBeCloseTo(c.answers.flat()[i]!, 9));
  });
  it.each(raw.speed)("speed in $bits bits, $batch at once", (c) => {
    expect(transformerParams(MODEL_PRESETS["llama3-8b"]).total).toBe(c.weights);
    expect(stepTime(MODEL_PRESETS["llama3-8b"], c.bits, c.batch, { bytesPerSecond: c.bytes_per_second, flops: c.flops }).speed).toBeCloseTo(c.tokens_per_second, 9);
  });
});

describe("rounding", () => {
  it("clips numbers outside the range, and keeps 0 exact", () => {
    const grid = levelGrid(0.5, 3, 4, true);
    expect(toLevel(99, grid)).toBeCloseTo(3, 12);
    expect(toLevel(-1, grid)).toBeCloseTo(0, 12);
    expect(toLevel(0, levelGrid(-1.3, 0.4, 3, true))).toBeCloseTo(0, 12);
  });
  it("inverts a matrix", () => {
    const m = [[4, 1, 0], [1, 3, 1], [0, 1, 2]];
    const inverse = invertMatrix(m);
    m.forEach((row, i) => row.forEach((_, j) => expect(row.reduce((s, v, k) => s + v * inverse[k]![j]!, 0)).toBeCloseTo(i === j ? 1 : 0, 12)));
  });
  it("lands on at most 2^bits − 1 different weights per scale, with both methods", () => {
    for (const rounding of ["nearest", "answers"] as const) {
      const { net: stored } = storeNet(net, design({ bits: 3, sharing: "unit", rounding }), points);
      const row = stored[1]!.weights.slice(0, 24).map((w) => w.toFixed(9));
      expect(new Set(row).size).toBeLessThanOrEqual(7);
    }
  });
  it("for answers keeps the sums of a layer closer than nearest does, though its weights move further", () => {
    const layer = net[1]!;
    const examples = points.map((p) => askNet(net, p.x)[0]!);
    const unseen = fresh.map((p) => askNet(net, p.x)[0]!);
    const gap = (weights: readonly number[]) => unseen.reduce((s, x) => s + layer.biases.reduce((t, _, u) => t + x.reduce((d, v, i) => d + v * (weights[u * 24 + i]! - layer.weights[u * 24 + i]!), 0) ** 2, 0), 0);
    const moved = (weights: readonly number[]) => weights.reduce((s, w, i) => s + (w - layer.weights[i]!) ** 2, 0);
    const [a, b] = [roundNearest(layer, 3, "unit"), roundForAnswers(layer, 3, "unit", examples)];
    expect(gap(b)).toBeLessThan(gap(a) / 3);
    expect(moved(b)).toBeGreaterThan(moved(a));
  });
});

describe("storing the network", () => {
  it("starts from the original and ends at the stored one, one input at a time", () => {
    const stored = storeNet(net, design({ rounding: "answers", valueBits: 8 }), points);
    expect(stored.frames).toHaveLength(1 + 2 + QUANT_NET.width * 2);
    expect(stored.frames[0]!.net).toBe(net);
    expect(stored.frames.at(-1)!.net).toEqual(stored.net);
    expect(stored.frames.at(-1)!.grids).toEqual(stored.grids);
  });
  it("changes nothing at 16 bits, and only one layer with `only`", () => {
    expect(changed({ bits: 16 })).toBe(0);
    const one = storeNet(net, design(), points, 1).net;
    expect(one[0]!.weights).toEqual(net[0]!.weights);
    expect(one[1]!.weights).not.toEqual(net[1]!.weights);
    expect(one[2]!.weights).toEqual(net[2]!.weights);
  });
  it("counts bits with scales and the layer kept in 8", () => {
    expect(averageBits(net, design())).toBe(4);
    expect(averageBits(net, design({ sharing: "group" }))).toBe(4.5);
    expect(averageBits(net, design({ bits: 3, keep: 0 }))).toBeCloseTo(3 + (5 * 48) / 696, 12);
  });
  it("needs a narrower range for the examples from the middle", () => {
    const top = (calibration: QuantDesign["calibration"]) => valueGrids(net, design({ valueBits: 8, calibration }), points).slice(0, 2).map((g) => g!.step);
    top("middle").forEach((step, l) => expect(step).toBeLessThan(top("typical")[l]!));
  });
});

describe("what the lesson says", () => {
  it("1: speed follows the size of the weights", () => {
    expect([16, 8, 4].map((b) => Number(speed(b).toFixed(1)))).toEqual([6.2, 12.5, 24.9]);
  });
  it("2: fine for a long time, then it breaks", () => {
    expect([8, 4, 3, 2].map((bits) => changed({ bits }))).toEqual([0.3, 2.7, 8.4, 78.4]);
    const { net: broken } = storeNet(net, design({ bits: 2 }), points);
    expect(broken.flatMap((l) => l.weights).filter((w) => w === 0).length / 696).toBeGreaterThan(0.5);
  });
  it("3: rounding for the answers, and layer 1 in 8 bits", () => {
    const base = { bits: 3, sharing: "unit" } as const;
    expect([changed(base), changed({ ...base, rounding: "answers" }), changed({ ...base, rounding: "answers", keep: 0 })]).toEqual([6.6, 3.1, 1.8]);
    expect(averageBits(net, design({ ...base, keep: 0 })).toFixed(2)).toBe("3.35");
  });
  it("4: values need good examples, and a shift", () => {
    expect(calibrationPoints(points, "middle")).toHaveLength(4);
    expect([changed({ bits: 16, valueBits: 8 }), changed({ bits: 16, valueBits: 8, calibration: "middle" }), changed({ bits: 16, valueBits: 4 }), changed({ bits: 16, valueBits: 4, shifted: true })]).toEqual([0.3, 3.2, 6.1, 2.5]);
  });
  it("5: with 64 answers at once, 4 bits are no faster than 16", () => {
    expect(speed(16, 64).toFixed(0)).toBe("249");
    expect(speed(4, 64)).toBe(speed(16, 64));
  });
});

describe("the challenge", () => {
  it("is met by exactly one way of storing the weights, and not by the opening design", () => {
    const winners = new Set<string>();
    for (const bits of [2, 3, 4, 5, 6, 8, 16])
      for (const sharing of ["matrix", "unit", "group"] as const)
        for (const rounding of ["nearest", "answers"] as const)
          for (const keep of [null, 0, 1, 2]) {
            if (speed(averageBits(net, design({ bits, sharing, keep }))) < 28) continue;
            for (const valueBits of [8, 4])
              for (const shifted of [false, true])
                for (const calibration of ["middle", "typical"] as const) if (changed({ bits, sharing, rounding, keep, valueBits, shifted, calibration }) <= 2) winners.add(`${bits} ${sharing} ${rounding} ${keep} | ${valueBits} ${calibration}`);
          }
    expect([...winners]).toEqual(["3 unit answers 0 | 8 typical"]);
    expect(speed(4)).toBeLessThan(28);
  }, 30_000); // tries every design, which takes a while on a busy computer
  it("leaves the network right on new points", () => {
    expect(rightShare({ net, grids: [] }, fresh)).toBeGreaterThan(0.99);
    expect(rightShare(storeNet(net, design({ bits: 2 }), points), fresh)).toBeLessThan(0.3);
  });
});
