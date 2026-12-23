import { describe, expect, it } from "vitest";
import { GiB, MiB } from "@glassbox/inference-core";
import { CONCEPT_OF, CYCLE, CYCLE_LENGTH, RANGES, fillAt, machineSpec, manualFill, rangeIndexFor, readoutOf, stackShare, timeAtFill, tipOf, tokensPerMark } from "./model";

describe("range knob", () => {
  it("steps 1 MiB × 4^k up to 1 TiB", () => {
    expect(RANGES[0]).toBe(MiB);
    expect(RANGES[5]).toBe(GiB);
    expect(RANGES.at(-1)).toBe(1024 * GiB);
  });

  it("picks the smallest range that holds the request, so a full drawer is 25–100% of scale", () => {
    expect(rangeIndexFor(MiB)).toBe(0);
    expect(rangeIndexFor(MiB + 1)).toBe(1);
    expect(rangeIndexFor(2 * GiB)).toBe(6); // 4 GiB range
    expect(() => rangeIndexFor(2048 * GiB)).toThrow(RangeError);
  });

  it("covers every in-range configuration", () => {
    const largest = machineSpec({ numLayers: 80, numKvHeads: 64, headDim: 256, batchSize: 64, contextLength: 32768, precision: "FP32" });
    expect(largest.rangeBytes).toBeGreaterThanOrEqual(largest.estimate.bytesPerRequest);
    const smallest = machineSpec({ numLayers: 12, numKvHeads: 1, headDim: 64, batchSize: 1, contextLength: 128, precision: "INT4" });
    expect(smallest.rangeIndex).toBe(0);
  });
});

describe("card marks", () => {
  it("never draws more than 48 edges", () => {
    expect(tokensPerMark(32)).toBe(1);
    expect(tokensPerMark(48)).toBe(1);
    expect(tokensPerMark(49)).toBe(2);
    expect(tokensPerMark(4096)).toBe(128);
    expect(32768 / tokensPerMark(32768)).toBeLessThanOrEqual(48);
  });
});

describe("fillAt — scripted request", () => {
  const S = 4096;
  const P = 1024;
  it("goes empty → prefill (all prompt tokens at once) → decode → full → freed", () => {
    expect(fillAt(0, P, S)).toEqual({ filed: 0, phase: "empty" });
    expect(fillAt(CYCLE.empty + 0.01, P, S)).toEqual({ filed: P, phase: "prefill" });
    const decodeStart = CYCLE.empty + CYCLE.prefill;
    expect(fillAt(decodeStart + 1e-6, P, S)).toEqual({ filed: P, phase: "decode" });
    expect(fillAt(decodeStart + CYCLE.decode - 1e-9, P, S).filed).toBe(S);
    expect(fillAt(decodeStart + CYCLE.decode + 0.1, P, S)).toEqual({ filed: S, phase: "full" });
    expect(fillAt(CYCLE_LENGTH - 0.01, P, S)).toEqual({ filed: 0, phase: "freed" });
  });

  it("decode files whole tokens and never goes backwards", () => {
    let last = 0;
    for (let t = 0; t < CYCLE.empty + CYCLE.prefill + CYCLE.decode; t += 0.013) {
      const { filed } = fillAt(t, P, S);
      expect(Number.isInteger(filed)).toBe(true);
      expect(filed).toBeGreaterThanOrEqual(last);
      last = filed;
    }
  });

  it("loops, and clamps a prompt longer than the context", () => {
    expect(fillAt(CYCLE_LENGTH + 0.1, P, S)).toEqual(fillAt(0.1, P, S));
    expect(fillAt(CYCLE.empty + 0.1, 9999, 128).filed).toBe(128);
  });
});

describe("drawn quantities come from the core estimate", () => {
  const spec = machineSpec({ numLayers: 32, numKvHeads: 32, headDim: 128, batchSize: 8, contextLength: 4096, precision: "FP16" });
  it("Llama-2-7B shape: 2 GiB per request sits in the 4 GiB range at half scale", () => {
    expect(spec.estimate.bytesPerRequest).toBe(2 * GiB);
    expect(spec.rangeBytes).toBe(4 * GiB);
    expect(stackShare(spec, 4096)).toBe(0.5);
    expect(stackShare(spec, 0)).toBe(0);
  });

  it("readout multiplies one request by the batch", () => {
    expect(readoutOf(spec, { filed: 4096, phase: "full" })).toBe("context full · 4,096 tok · 2.00 GiB × 8 = 16.00 GiB");
  });

  it("metadata share is the quantization overhead fraction", () => {
    const q = machineSpec({ numLayers: 32, numKvHeads: 8, headDim: 128, batchSize: 1, contextLength: 4096, precision: "INT4" });
    expect(q.metadataShare).toBeCloseTo(16 / 80, 12);
    expect(spec.metadataShare).toBe(0);
  });
});

describe("interaction helpers", () => {
  const S = 4096;
  const P = 1024;
  it("timeAtFill resumes playback exactly where the reader left the drawer", () => {
    for (const filed of [0, P, P + 1, 2000, 3333, S - 1, S]) {
      expect(fillAt(timeAtFill(filed, P, S), P, S).filed).toBe(filed);
    }
  });

  it("a count inside the prompt resumes at the start of decode", () => {
    expect(fillAt(timeAtFill(300, P, S), P, S)).toEqual({ filed: P, phase: "decode" });
  });

  it("manualFill clamps and names the phase", () => {
    expect(manualFill(-5, P, S)).toEqual({ filed: 0, phase: "empty" });
    expect(manualFill(500.4, P, S)).toEqual({ filed: 500, phase: "prefill" });
    expect(manualFill(2000, P, S)).toEqual({ filed: 2000, phase: "decode" });
    expect(manualFill(99999, P, S)).toEqual({ filed: S, phase: "full" });
  });

  it("tooltips quote the spec's own numbers", () => {
    const spec = machineSpec({ numLayers: 32, numKvHeads: 8, headDim: 128, batchSize: 8, contextLength: 8192, precision: "FP16" });
    expect(tipOf("drawer", spec, 4)).toEqual({ title: "Request 5 of 8", body: "Its own drawer: up to 1.00 GiB at 8,192 tokens.", action: "Click: batch = 5" });
    expect(tipOf("drawer", spec, 20).title).toBe("Free slot 21");
    expect(tipOf("stack", spec).body).toContain("128.00 KiB");
    expect(tipOf("tabs", spec).title).toBe("8 KV heads");
    expect(tipOf("knob", spec).title).toBe("Range knob · 1 GiB");
  });

  it("every part maps to a formula term or to none", () => {
    expect(CONCEPT_OF.drawer).toBe("batch");
    expect(CONCEPT_OF.tabs).toBe("heads");
    expect(CONCEPT_OF.knob).toBeNull();
  });
});
