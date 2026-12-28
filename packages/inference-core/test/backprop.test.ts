import { describe, expect, it } from "vitest";
import raw from "../../../practice/21-backpropagation/expected.json";
import { backward, batchGradient, countWeights, createNetwork, forward, gradientSizes, NET_EXAMPLES, nudge, trainNetwork, type Activation, type NetDesign, type Network } from "../src/index.js";

const design = (patch: Partial<NetDesign> = {}): NetDesign => ({ depth: 8, activation: "relu", scale: 1, skip: false, ...patch });
const first = (patch: Partial<NetDesign>) => gradientSizes(createNetwork(design(patch), 1))[0]!;
const after = (patch: Partial<NetDesign>, seed = 1) => trainNetwork(createNetwork(design(patch), seed), 0.1, 400).losses.at(-1)!;

describe("practice/21-backpropagation/expected.json matches inference-core", () => {
  it.each(raw.cases)("$name", (c) => {
    const net: Network = { design: design({ depth: 2, activation: c.f as Activation, skip: c.skip }), weights: raw.weights, biases: raw.biases };
    const pass = forward(net, raw);
    const got = backward(net, raw, pass);
    expect(pass.output).toBeCloseTo(c.output, 9);
    got.weights.flat(2).forEach((g, i) => expect(g).toBeCloseTo(c.weight_grads.flat(2)[i]!, 9));
    got.biases.flat().forEach((g, i) => expect(g).toBeCloseTo(c.bias_grads.flat()[i]!, 9));
  });
});

describe("backward", () => {
  it.each([["sigmoid", false], ["tanh", true], ["relu", false], ["relu", true]] as const)("agrees with a nudge on every weight: %s, skip %s", (activation, skip) => {
    const net = createNetwork(design({ depth: 4, activation, skip }), 3);
    const example = NET_EXAMPLES[2]!;
    const { weights } = backward(net, example, forward(net, example));
    weights.forEach((layer, l) => layer.forEach((row, j) => row.forEach((g, i) => expect(nudge(net, example, l, j, i)).toBeCloseTo(g, 5))));
  });
  it("gives a batch the mean of its examples", () => {
    const net = createNetwork(design({ depth: 2, activation: "tanh" }), 1);
    const one = (i: number) => backward(net, NET_EXAMPLES[i]!, forward(net, NET_EXAMPLES[i]!)).weights[0]![0]![0]!;
    expect(batchGradient(net, [NET_EXAMPLES[0]!, NET_EXAMPLES[5]!]).gradient.weights[0]![0]![0]).toBeCloseTo((one(0) + one(5)) / 2, 12);
  });
  it("counts weights and biases", () => {
    expect(countWeights(createNetwork(design({ depth: 3 }), 1))).toBe(12 + 20 + 20 + 5);
  });
});

describe("what the lesson says", () => {
  it("sigmoids starve the front of a deep network", () => {
    expect(first({ activation: "sigmoid", depth: 2 })).toBeGreaterThan(0.01);
    expect(first({ activation: "sigmoid" })).toBeLessThan(1e-5);
    expect(after({ activation: "sigmoid" })).toBeCloseTo(0.5, 2);
  });
  it("the size of the starting weights decides for ReLU", () => {
    expect(after({ scale: 0.6 })).toBeCloseTo(0.5, 3);
    expect(after({ scale: 1.4 })).toBeLessThan(0.01);
    expect(after({ scale: 2.5 })).toBe(Infinity);
  });
  it("skips rescue small weights and overflow with large ones", () => {
    expect(after({ scale: 0.6, skip: true })).toBeLessThan(0.01);
    expect(after({ scale: 1.4, skip: true })).toBe(Infinity);
  });
  it("the challenge can be passed two ways", () => {
    for (const patch of [{ activation: "tanh", scale: 1.4 }, { activation: "tanh", scale: 0.6, skip: true }] as const) {
      for (const seed of [1, 2, 3, 4, 5]) expect(after(patch, seed)).toBeLessThan(0.05);
      const sizes = gradientSizes(createNetwork(design(patch), 1));
      expect(Math.min(...sizes)).toBeGreaterThan(0.01);
      expect(Math.max(...sizes)).toBeLessThan(10);
    }
    expect(after({ activation: "tanh", scale: 0.6 })).toBeGreaterThan(0.4);
  });
});
