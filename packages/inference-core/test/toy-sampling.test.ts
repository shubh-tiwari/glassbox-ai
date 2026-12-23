import { describe, expect, it } from "vitest";
import { landedShare, runToy, sampleIndex, seededRandom, topK, topP, toyVelocity, type ToyTarget } from "../src/index.js";

describe("topK / topP / sampleIndex", () => {
  const probs = [0.5, 0.3, 0.2];
  const close = (got: number[], want: number[]) => {
    expect(got).toHaveLength(want.length);
    got.forEach((value, i) => expect(value).toBeCloseTo(want[i]!, 12));
  };
  it("top-k keeps the k largest and renormalizes", () => {
    close(topK(probs, 2), [0.625, 0.375, 0]);
    expect(topK(probs, 5)).toEqual(probs);
    expect(() => topK(probs, 0)).toThrow(RangeError);
  });
  it("top-p keeps the smallest set reaching p", () => {
    expect(topP(probs, 0.5)).toEqual([1, 0, 0]); // 0.5 alone reaches 0.5
    close(topP(probs, 0.7), [0.625, 0.375, 0]); // 0.5 < 0.7, 0.8 ≥ 0.7
    expect(topP(probs, 1)).toEqual(probs);
    expect(() => topP(probs, 0)).toThrow(RangeError);
  });
  it("order of the input does not matter", () => {
    expect(topK([0.2, 0.5, 0.3], 1)).toEqual([0, 1, 0]);
  });
  it("sampleIndex is the inverse CDF and skips dropped tokens", () => {
    expect(sampleIndex(probs, 0)).toBe(0);
    expect(sampleIndex(probs, 0.5)).toBe(1);
    expect(sampleIndex(probs, 0.81)).toBe(2);
    expect(sampleIndex([0, 1, 0], 0.999)).toBe(1);
  });
  it("seededRandom repeats for the same seed", () => {
    const a = seededRandom(7);
    const b = seededRandom(7);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
    expect(seededRandom(8)()).not.toBe(seededRandom(7)());
  });
});

describe("exact toy diffusion", () => {
  const point: ToyTarget = { blobs: [{ x: 1.5, y: -0.5, weight: 1 }], sigma: 0 };

  it("a single point target has a straight field: v = (x − μ) / t", () => {
    const [vx, vy] = toyVelocity(0.3, 0.9, 0.4, point);
    expect(vx).toBeCloseTo((0.3 - 1.5) / 0.4, 10);
    expect(vy).toBeCloseTo((0.9 + 0.5) / 0.4, 10);
  });

  it("so one Euler step lands every sample exactly on it", () => {
    const run = runToy({ target: point, steps: 1, count: 50, seed: 3 });
    const last = run.frames[1]!;
    for (let i = 0; i < 50; i++) {
      expect(last[2 * i]).toBeCloseTo(1.5, 10);
      expect(last[2 * i + 1]).toBeCloseTo(-0.5, 10);
    }
  });

  it("recovers a Gaussian's mean and spread with enough steps", () => {
    const target: ToyTarget = { blobs: [{ x: 1, y: 2, weight: 1 }], sigma: 0.5 };
    const last = runToy({ target, steps: 200, count: 4000, seed: 11 }).frames[200]!;
    let mx = 0, my = 0;
    for (let i = 0; i < 4000; i++) { mx += last[2 * i]!; my += last[2 * i + 1]!; }
    mx /= 4000; my /= 4000;
    let varX = 0;
    for (let i = 0; i < 4000; i++) varX += (last[2 * i]! - mx) ** 2;
    expect(mx).toBeCloseTo(1, 1);
    expect(my).toBeCloseTo(2, 1);
    expect(Math.sqrt(varX / 4000)).toBeCloseTo(0.5, 1);
  });

  const two: ToyTarget = { blobs: [{ x: -2, y: 0, weight: 0.75 }, { x: 2, y: 0, weight: 0.25 }], sigma: 0.25 };

  it("splits samples between blobs by their weights", () => {
    const last = runToy({ target: two, steps: 100, count: 4000, seed: 5 }).frames[100]!;
    let left = 0;
    for (let i = 0; i < 4000; i++) if (last[2 * i]! < 0) left++;
    expect(left / 4000).toBeGreaterThan(0.72);
    expect(left / 4000).toBeLessThan(0.78);
    expect(landedShare(last, two, 3 * two.sigma)).toBeGreaterThan(0.95);
  });

  it("guidance: scale 0 is unconditional, scale 1 follows the prompt", () => {
    const condition: ToyTarget = { blobs: [two.blobs[1]!], sigma: two.sigma };
    const base = runToy({ target: two, steps: 40, count: 500, seed: 9 });
    const zero = runToy({ target: two, condition, scale: 0, steps: 40, count: 500, seed: 9 });
    expect(Array.from(zero.frames[40]!)).toEqual(Array.from(base.frames[40]!));
    const one = runToy({ target: two, condition, scale: 1, steps: 40, count: 500, seed: 9 });
    expect(landedShare(one.frames[40]!, condition, 3 * two.sigma)).toBeGreaterThan(0.95);
    expect(one.evaluations).toBe(80);
    expect(base.evaluations).toBe(40);
  });

  it("is deterministic in the seed and rejects bad step counts", () => {
    const a = runToy({ target: two, steps: 5, count: 10, seed: 1 });
    const b = runToy({ target: two, steps: 5, count: 10, seed: 1 });
    const c = runToy({ target: two, steps: 5, count: 10, seed: 2 });
    expect(Array.from(a.frames[5]!)).toEqual(Array.from(b.frames[5]!));
    expect(Array.from(a.frames[0]!)).not.toEqual(Array.from(c.frames[0]!));
    expect(a.times[0]).toBe(1);
    expect(a.times[5]).toBeCloseTo(0, 12);
    expect(() => runToy({ target: two, steps: 0, count: 10, seed: 1 })).toThrow(RangeError);
  });
});
