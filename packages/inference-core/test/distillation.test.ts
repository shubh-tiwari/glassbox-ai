import { describe, expect, it } from "vitest";
import raw from "../../../practice/43-distillation/expected.json";
import {
  BEST_SHARE,
  bestHump,
  BLIND_SPOT,
  classOf,
  distill,
  distillLoss,
  klDivergence,
  mlpLogits,
  mlpSize,
  shareRight,
  soften,
  STUDENTS,
  studentParameters,
  studentScore,
  teacherNet,
  TEACHER_PARAMETERS,
  trueChances,
  TWO_KINDS,
  type DistillDesign,
} from "../src/index.js";

const PLAIN: DistillDesign = { teacher: "careful", from: "chances", temperature: 1, extra: 0, truth: 0, neurons: 12 };
const GOOD: DistillDesign = { teacher: "careful", from: "chances", temperature: 2, extra: 200, truth: 0.7, neurons: 8 };
const mean = (design: DistillDesign) => Array.from({ length: STUDENTS }, (_, seed) => studentScore(design, seed)).reduce((a, b) => a + b, 0) / STUDENTS;

describe("distillation", () => {
  it("matches the numbers of the exercise", () => {
    for (const c of raw.soften) soften(c.logits, c.temperature).forEach((p, i) => expect(p).toBeCloseTo(c.chances[i]!, 9));
    for (const c of raw.loss) expect(distillLoss(c.student, c.teacher, c.label, c.temperature, c.truth)).toBeCloseTo(c.loss, 9);
  });

  it("softens without changing the favourite", () => {
    const [hard, soft] = [soften([4, 1, -2]), soften([4, 1, -2], 5)];
    expect(soft[1]!).toBeGreaterThan(hard[1]!);
    expect(soft[0]!).toBeGreaterThan(soft[1]!);
    expect(soft.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
  });

  it("counts parameters and trains both teachers", () => {
    expect(mlpSize([2, 24, 24, 3])).toBe(TEACHER_PARAMETERS);
    expect(studentParameters(8)).toBe(2 * 8 + 8 + 8 * 3 + 3);
    const [careful, biased] = (["careful", "biased"] as const).map((kind) => shareRight((at) => classOf(teacherNet(kind), at)));
    expect(careful!).toBeGreaterThan(BEST_SHARE - 0.02);
    expect(biased!).toBeLessThan(careful! - 0.06);
  });

  it("nobody beats the best possible, which knows the true chances", () => {
    const run = distill({ ...PLAIN, extra: 800, neurons: 24 }, 0);
    for (const right of run.right) expect(right).toBeLessThanOrEqual(BEST_SHARE + 1e-12);
  });

  it("the blind spot is where the biased teacher calls foxes dogs", () => {
    const at = [BLIND_SPOT.x, BLIND_SPOT.y] as const;
    const chances = trueChances(at);
    expect(chances.indexOf(Math.max(...chances))).toBe(1);
    expect(classOf(teacherNet("careful"), at)).toBe(1);
    expect(classOf(teacherNet("biased"), at)).toBe(2);
  });

  it("is the same each time for the same seed", () => {
    const [a, b] = [distill(PLAIN, 3, 4), distill(PLAIN, 3, 4)];
    expect(a.right).toEqual(b.right);
    expect(a.nets).toHaveLength(5);
    expect(distill(PLAIN, 4, 4).right).not.toEqual(a.right);
    expect(mlpLogits(a.nets[4]!, [0.2, 0.1])).toEqual(mlpLogits(b.nets[4]!, [0.2, 0.1]));
  });

  it("chances teach more than the favourite, and that more than labels", () => {
    const [labels, choice, chances] = (["labels", "choice", "chances"] as const).map((from) => mean({ ...PLAIN, from }));
    expect(choice!).toBeGreaterThan(labels! + 0.03);
    expect(chances!).toBeGreaterThan(choice! + 0.01);
  });

  it("a softer teacher helps with few animals", () => {
    expect(mean({ ...PLAIN, temperature: 4 })).toBeGreaterThan(mean(PLAIN) + 0.01);
  });
});

describe("a student with room for one hump", () => {
  it("KL is zero only for the same chances", () => {
    expect(klDivergence(TWO_KINDS, TWO_KINDS)).toBe(0);
    expect(klDivergence([0.5, 0.5], [0.9, 0.1])).toBeGreaterThan(0);
  });
  it("covers both, or picks the larger one", () => {
    const [cover, pick] = [bestHump("cover"), bestHump("pick")];
    expect(cover.missed).toBeLessThan(0.01);
    expect(cover.between).toBeGreaterThan(0.3);
    expect(pick.middle).toBe(12);
    expect(pick.between).toBeLessThan(0.02);
    expect(pick.missed).toBeCloseTo(0.4, 1);
  });
});

describe("the challenge", () => {
  const LIMITS = { careful: 0.837, biased: 0.79 } as const;
  const holds = (d: DistillDesign, teacher: "careful" | "biased") => mean({ ...d, teacher }) >= LIMITS[teacher];
  it("is met with the well taught teacher", () => expect(holds(GOOD, "careful")).toBe(true));
  it("is met with the blind spot", () => expect(holds(GOOD, "biased")).toBe(true));
  it("fails with the favourite only", () => expect(holds({ ...GOOD, from: "choice" }, "careful")).toBe(false));
  it("fails with labels only", () => expect(holds({ ...GOOD, from: "labels" }, "careful")).toBe(false));
  it("fails with a high temperature", () => expect(holds({ ...GOOD, temperature: 8 }, "biased")).toBe(false));
  it("fails without true labels", () => expect(holds({ ...GOOD, truth: 0 }, "biased")).toBe(false));
  it("fails without extra animals", () => expect(holds({ ...GOOD, extra: 0 }, "careful")).toBe(false));
  it("has a size and a question limit that the opening breaks", () => {
    expect(studentParameters(GOOD.neurons)).toBeLessThanOrEqual(60);
    expect(studentParameters(12)).toBeGreaterThan(60);
  });
});
