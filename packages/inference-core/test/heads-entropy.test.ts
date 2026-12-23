import { describe, expect, it } from "vitest";
import { attend, entropyBits, handBuiltHead, softmax } from "../src/index.js";

const IDS = [0, 1, 2, 3, 0, 4]; // "the cat sat on the mat"
const identity = IDS.map((_, i) => IDS.map((_, j) => (i === j ? 1 : 0)));
const weights = (kind: Parameters<typeof handBuiltHead>[0], strength: number, causal = true) => {
  const { q, k } = handBuiltHead(kind, IDS, strength);
  return attend(q, k, identity, causal).weights;
};

describe("hand-built attention heads", () => {
  it("previous: the largest weight is on the token before", () => {
    const w = weights("previous", 8);
    for (let i = 1; i < IDS.length; i++) expect(w[i]!.indexOf(Math.max(...w[i]!))).toBe(i - 1);
  });
  it("first: the largest weight is on token 0", () => {
    const w = weights("first", 8);
    for (const row of w) expect(row.indexOf(Math.max(...row))).toBe(0);
  });
  it("same: the second 'the' splits its weight between both copies", () => {
    const w = weights("same", 20);
    expect(w[4]![0]).toBeCloseTo(0.5, 2);
    expect(w[4]![4]).toBeCloseTo(0.5, 2);
  });
  it("uniform: token i spreads 1/(i+1) over what it can see", () => {
    const w = weights("uniform", 5);
    expect(w[3]!.slice(0, 4)).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(w[3]![4]).toBe(0);
  });
  it("without the mask, uniform spreads over every token", () => {
    expect(weights("uniform", 5, false)[0]).toEqual(new Array(6).fill(1 / 6));
  });
  it("strength 0 makes every head uniform", () => {
    expect(weights("previous", 0)).toEqual(weights("uniform", 3));
  });
  it("every row sums to 1", () => {
    for (const kind of ["previous", "first", "same", "uniform"] as const) for (const row of weights(kind, 6)) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it("rejects a token id that does not fit", () => {
    expect(() => handBuiltHead("same", [9], 1, 8)).toThrow(RangeError);
  });
});

describe("entropyBits", () => {
  it("is 2 bits for four equal choices and 0 for a certain one", () => {
    expect(entropyBits([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(2, 12);
    expect(entropyBits([1, 0, 0])).toBe(0);
  });
  it("falls as temperature falls", () => {
    const logits = [3, 2, 1, 0];
    expect(entropyBits(softmax(logits, 0.5))).toBeLessThan(entropyBits(softmax(logits, 1)));
    expect(entropyBits(softmax(logits, 1))).toBeLessThan(entropyBits(softmax(logits, 2)));
  });
});
