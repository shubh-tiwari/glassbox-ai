import { describe, expect, it } from "vitest";
import { RELEASES, comparison, judged, perfectQuality, seededRandom, simulateReleases, summarizeReleases, type PipelineDesign } from "../src/index.js";

const NONE: PipelineDesign = { tasks: 200, judge: "quick", gate: "none", paired: false, fresh: false, canary: false, monitoring: false, bundle: 1 };
const FULL: PipelineDesign = { tasks: 2000, judge: "tuned", gate: "higher", paired: true, fresh: true, canary: true, monitoring: true, bundle: 1 };

describe("release pipeline simulation", () => {
  it("an imperfect judge shrinks a true difference by 2a - 1", () => {
    expect(judged(0.8, 1)).toBeCloseTo(0.8, 12);
    expect(judged(0.8, 0.5)).toBeCloseTo(0.5, 12);
    expect(judged(0.8, 0.75) - judged(0.7, 0.75)).toBeCloseTo(0.1 * 0.5, 12);
  });

  it("the standard error matches graded answers simulated one by one", () => {
    const [p, q, accuracy, match, n] = [0.7, 0.75, 0.9, 0.6, 200];
    const { difference, error } = comparison(p, q, n, accuracy, match);
    const random = seededRandom(5);
    // Joint distribution of two yes/no results with the given correlation.
    const both = p * q + match * Math.sqrt(p * (1 - p) * q * (1 - q));
    const samples = Array.from({ length: 4000 }, () => {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const u = random();
        const a = u < p;
        const b = u < both || (u >= p && u < p + q - both);
        const verdict = (good: boolean) => (random() < accuracy ? good : !good);
        sum += Number(verdict(b)) - Number(verdict(a));
      }
      return sum / n;
    });
    const mean = samples.reduce((x, y) => x + y, 0) / samples.length;
    const sd = Math.sqrt(samples.reduce((x, y) => x + (y - mean) ** 2, 0) / samples.length);
    expect(mean).toBeCloseTo(difference, 2);
    expect(Math.abs(sd / error - 1)).toBeLessThan(0.05);
  });

  it("is deterministic, and only live releases change quality", () => {
    const h = simulateReleases(FULL, 3);
    expect(simulateReleases(FULL, 3)).toEqual(h);
    expect(h.releases).toHaveLength(RELEASES.count);
    h.releases.forEach((r, i) => {
      if (r.fate === "live") expect(Math.sign(h.quality[i + 1]! - h.quality[i]!)).toBe(Math.sign(r.change));
      else expect(h.quality[i + 1]).toBe(h.quality[i]);
    });
  });

  it("changes shipped together share one fate", () => {
    const { releases } = simulateReleases({ ...FULL, bundle: 4 }, 3);
    expect(releases).toHaveLength(RELEASES.count);
    releases.forEach((r, i) => expect(r.fate).toBe(releases[i - (i % 4)]!.fate));
    expect(summarizeReleases({ ...FULL, bundle: 4 }, 20, 1).dollarsPerYear).toBeCloseTo(summarizeReleases(FULL, 20, 1).dollarsPerYear / 4, 6);
  });

  it("without any checks everything reaches everyone", () => {
    const s = summarizeReleases(NONE, 50, 1);
    expect(s.harmfulToAll).toBe(s.harmful);
    expect(s.helpfulLost).toBe(0);
    expect(s.dollarsPerYear).toBe(0);
  });

  it("each part does its job", () => {
    const full = summarizeReleases(FULL, 200, 1);
    const without = (patch: Partial<PipelineDesign>) => summarizeReleases({ ...FULL, ...patch }, 200, 1);
    expect(without({ canary: false }).harmfulToAll).toBeGreaterThan(1.4 * full.harmfulToAll);
    expect(without({ fresh: false }).harmfulToAll).toBeGreaterThan(1.2 * full.harmfulToAll);
    expect(without({ paired: false }).helpfulLost).toBeGreaterThan(full.helpfulLost);
    expect(without({ judge: "quick" }).helpfulLost).toBeGreaterThan(full.helpfulLost);
    expect(without({ gate: "better" }).helpfulLost).toBeGreaterThan(2 * full.helpfulLost);
    expect(perfectQuality(200, 1).at(-1)).toBeGreaterThan(full.finalQuality);
  });
});
