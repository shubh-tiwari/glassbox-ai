import { describe, expect, it } from "vitest";
import raw from "../../../practice/22-position-encoding/expected.json";
import { ROPE, nounBefore, pairScores, positionReport, positionScore, positionSpeeds, ropeSpeeds, ropeStretched, ropeTurn, type PositionDesign } from "../src/attention/rope.js";

const rope: PositionDesign = { method: "rope", base: 10_000, stretch: "none" };
const close = (got: readonly number[], want: readonly number[]) => (expect(got).toHaveLength(want.length), got.forEach((x, i) => expect(x).toBeCloseTo(want[i]!, 9)));

describe("practice/22-position-encoding/expected.json matches inference-core", () => {
  it.each(raw.speeds)("speeds: dim $dim, base $base", (c) => close(ropeSpeeds(c.dim / 2, c.base), c.speeds));
  it.each(raw.same_word)("same word, $distance apart", (c) => expect(positionScore("rope", ropeSpeeds(8, 10_000), 0, c.distance)).toBeCloseTo(c.score, 9));
  it.each(raw.stretch)("stretch: $name", (c) => close(ropeStretched(ropeSpeeds(c.dim / 2, c.base), c.trained, c.factor, "slow"), c.speeds));
});

describe("position encodings", () => {
  const speeds = positionSpeeds(rope);
  it("turned vectors give the same score as the dials", () => {
    const word = Array.from({ length: ROPE.pairs }, () => [1, 0]).flat();
    const [a, b] = [ropeTurn(word, 5, speeds), ropeTurn(word, 12, speeds)];
    expect(a.reduce((sum, x, i) => sum + x * b[i]!, 0) / ROPE.pairs).toBeCloseTo(positionScore("rope", speeds, 5, 12), 12);
  });
  it("RoPE sees only the distance, added sinusoids also see the place", () => {
    expect(positionScore("rope", speeds, 1000, 1007)).toBeCloseTo(positionScore("rope", speeds, 0, 7), 9);
    expect(positionReport(rope).drift).toBeLessThan(1e-9);
    expect(positionReport({ ...rope, method: "added" }).drift).toBeGreaterThan(0.05);
  });
  it("every method gives the same word in the first place a score of 1", () => {
    for (const method of ["none", "added", "rope"] as const) expect(positionScore(method, speeds, 0, 0)).toBeCloseTo(1, 12);
    pairScores("rope", speeds, 0, 500).forEach((x) => expect(Math.abs(x)).toBeLessThanOrEqual(1));
  });
  it("without positions, both nouns look the same", () => {
    expect(nounBefore({ ...rope, method: "none" })).toEqual([0.5, 0.5]);
    expect(nounBefore(rope)[0]).toBeGreaterThan(0.9);
  });
  it("slowing every pair blurs neighbours; slowing the slow ones does not", () => {
    const [none, all, slow] = (["none", "all", "slow"] as const).map((stretch) => positionReport({ ...rope, stretch }));
    expect([none!.unseen, all!.unseen, slow!.unseen]).toEqual([2, 0, 0]);
    expect(all!.step).toBeLessThan(none!.step / 10);
    expect(slow!.step).toBeCloseTo(none!.step, 4);
  });
  it("with a small base, far words can look like neighbours", () => {
    const closest = (base: number) => Math.max(...Array.from({ length: ROPE.reads - 100 }, (_, i) => positionScore("rope", ropeSpeeds(ROPE.pairs, base), 0, i + 101)));
    expect(closest(10)).toBeCloseTo(0.84, 2);
    expect(closest(10_000)).toBeLessThan(0.73);
  });
});
