import { seededRandom } from "../random.js";

/**
 * GRPO on sums such as 47 + 38 + 25. For one question the model writes a group of answers, a program checks them,
 * and every answer is compared with the others of its group. The policy is tiny: three habits, each with its own logit.
 * What it can do stays fixed (a carry in the head often goes wrong). It only learns when to write a step out.
 */
export const GRPO = {
  answers: 64, // written and checked in every training step, whatever the group size
  rate: 0.3,
  /** Reward taken away per 100 tokens, if length costs anything. */
  price: 0.2,
  /** Chance that a step comes out right. */
  written: 0.99,
  headEasy: 0.97,
  headHard: 0.35,
  /** Tokens for a step in the head, a step written out, the final answer, and three more guesses. */
  tokens: { head: 2, written: 16, answer: 2, guesses: 6 },
  guesses: 4,
  start: [-2.2, -2.2, -2.9],
} as const;

export type SumLevel = "easy" | "medium" | "hard" | "mixed";
export type SumChecker = "anywhere" | "exact";
export type SumLength = "free" | "all" | "accepted";

export interface GrpoDesign {
  /** Which sums it practises on. */
  readonly level: SumLevel;
  /** Answers per question. */
  readonly group: number;
  readonly checker: SumChecker;
  /** Whose reward shrinks with every token: nobody's, every answer's, or only that of accepted answers. */
  readonly length: SumLength;
  readonly steps: number;
}

/** Chances of the three habits: write out an easy step, write out a step with a carry, end with several guesses. */
export type Habits = readonly [easy: number, hard: number, guess: number];

export interface SumStep {
  readonly from: number;
  readonly add: number;
  readonly to: number;
  readonly carry: boolean;
  readonly written: boolean;
  readonly ok: boolean;
}
export interface SumAttempt {
  readonly steps: readonly SumStep[];
  /** The number it arrived at. */
  readonly answer: number;
  /** It lists more numbers after its answer, each ten higher, in case it lost a carry. */
  readonly guesses: boolean;
  readonly tokens: number;
  /** One answer, and the right one. */
  readonly right: boolean;
  readonly accepted: boolean;
  readonly reward: number;
  readonly advantage: number;
}
export interface SumGroup {
  readonly numbers: readonly number[];
  readonly attempts: readonly SumAttempt[];
}
export interface GrpoShot {
  readonly step: number;
  readonly habits: Habits;
  /** Expected over the test questions: one right answer, and tokens per answer. */
  readonly right: number;
  readonly tokens: number;
  /** Share of answers in this step's groups that the checker accepted. */
  readonly accepted: number;
  /** Groups of this step: all accepted, all refused, or both. */
  readonly all: number;
  readonly none: number;
  /** The first group of this step. */
  readonly group: SumGroup;
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const habitsOf = (theta: readonly number[]): Habits => [sigmoid(theta[0]!), sigmoid(theta[1]!), sigmoid(theta[2]!)];
export const GRPO_START: Habits = habitsOf(GRPO.start);

const LENGTHS = { easy: 3, medium: 5, hard: 15 } as const;

/** Two-digit numbers to add. Easy sums never need a carry in the ones. */
export function drawSum(level: SumLevel, random: () => number): number[] {
  const kind = level === "mixed" ? (["easy", "medium", "hard"] as const)[Math.floor(random() * 3)]! : level;
  const numbers: number[] = [];
  let ones = 0;
  while (numbers.length < LENGTHS[kind]) {
    const tens = 1 + Math.floor(random() * 8);
    const one = kind === "easy" ? Math.floor(random() * (10 - ones)) : Math.floor(random() * 10);
    ones = (ones + one) % 10;
    numbers.push(tens * 10 + one);
  }
  return numbers;
}

const isCarry = (from: number, add: number) => (from % 10) + (add % 10) > 9;

/** Write one answer, following the habits. A carry that goes wrong is forgotten; any other slip is off by one. */
export function writeSum(numbers: readonly number[], [easy, hard, guess]: Habits, random: () => number): Pick<SumAttempt, "steps" | "answer" | "guesses" | "tokens"> {
  let total = numbers[0]!;
  let tokens: number = GRPO.tokens.answer;
  const steps = numbers.slice(1).map((add) => {
    const from = total;
    const carry = isCarry(from, add);
    const written = random() < (carry ? hard : easy);
    const ok = random() < (written ? GRPO.written : carry ? GRPO.headHard : GRPO.headEasy);
    total = from + add - (ok ? 0 : carry ? 10 : 1);
    tokens += written ? GRPO.tokens.written : GRPO.tokens.head;
    return { from, add, to: total, carry, written, ok };
  });
  const guesses = random() < guess;
  return { steps, answer: total, guesses, tokens: tokens + (guesses ? GRPO.tokens.guesses : 0) };
}

/** What the answer lists at the end. */
export const listedNumbers = ({ answer, guesses }: Pick<SumAttempt, "answer" | "guesses">): number[] => Array.from({ length: guesses ? GRPO.guesses : 1 }, (_, i) => answer + 10 * i);

/** "exact" reads the last number only. "anywhere" is happy if the right number appears among them. */
export const checkSum = (listed: readonly number[], truth: number, checker: SumChecker): boolean => (checker === "exact" ? listed.at(-1) === truth && listed.length === 1 : listed.includes(truth));

export const sumReward = (accepted: boolean, tokens: number, length: SumLength): number => (accepted ? 1 : 0) - (length === "all" || (length === "accepted" && accepted) ? (GRPO.price * tokens) / 100 : 0);

/** Each reward against its own group: minus the mean, divided by the spread. A group that agrees teaches nothing. */
export function groupAdvantages(rewards: readonly number[]): number[] {
  const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
  const spread = Math.sqrt(rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / rewards.length);
  return rewards.map((r) => (spread < 1e-9 ? 0 : (r - mean) / spread));
}

/** How an answer moves the three logits if its chance should go up: (did it) − (chance of it), added up. */
export function habitGradient(attempt: Pick<SumAttempt, "steps" | "guesses">, [easy, hard, guess]: Habits): [number, number, number] {
  const g: [number, number, number] = [0, 0, (attempt.guesses ? 1 : 0) - guess];
  for (const s of attempt.steps) g[s.carry ? 1 : 0] += (s.written ? 1 : 0) - (s.carry ? hard : easy);
  return g;
}

/** Steps with and without a carry, if nothing goes wrong. */
export function countSteps(numbers: readonly number[]): { easy: number; hard: number } {
  let [total, easy, hard] = [numbers[0]!, 0, 0];
  for (const add of numbers.slice(1)) {
    if (isCarry(total, add)) hard++;
    else easy++;
    total += add;
  }
  return { easy, hard };
}

/** Medium and hard sums that are never used for training. */
export const SUM_TESTS: readonly { easy: number; hard: number }[] = (() => {
  const random = seededRandom(99);
  return Array.from({ length: 200 }, (_, i) => countSteps(drawSum(i % 2 ? "hard" : "medium", random)));
})();

/** The chance of one right answer and the mean tokens over the test questions, worked out instead of sampled. */
export function testHabits([easy, hard, guess]: Habits, tests = SUM_TESTS): { right: number; tokens: number } {
  const e = easy * GRPO.written + (1 - easy) * GRPO.headEasy;
  const h = hard * GRPO.written + (1 - hard) * GRPO.headHard;
  const cost = (p: number) => p * GRPO.tokens.written + (1 - p) * GRPO.tokens.head;
  let [right, tokens] = [0, 0];
  for (const t of tests) {
    right += (1 - guess) * e ** t.easy * h ** t.hard;
    tokens += GRPO.tokens.answer + t.easy * cost(easy) + t.hard * cost(hard) + guess * GRPO.tokens.guesses;
  }
  return { right: right / tests.length, tokens: tokens / tests.length };
}

function answerGroup(numbers: readonly number[], habits: Habits, design: GrpoDesign, random: () => number): SumGroup {
  const truth = numbers.reduce((a, b) => a + b, 0);
  const raw = Array.from({ length: design.group }, () => {
    const attempt = writeSum(numbers, habits, random);
    const accepted = checkSum(listedNumbers(attempt), truth, design.checker);
    return { ...attempt, right: !attempt.guesses && attempt.answer === truth, accepted, reward: sumReward(accepted, attempt.tokens, design.length) };
  });
  const advantages = groupAdvantages(raw.map((a) => a.reward));
  return { numbers, attempts: raw.map((a, i) => ({ ...a, advantage: advantages[i]! })) };
}

/** Train. The shot at step s holds the habits before that step's update, and the groups written with them. */
export function runGrpo(design: GrpoDesign, seed: number): GrpoShot[] {
  const random = seededRandom(seed);
  const theta: number[] = [...GRPO.start];
  const questions = GRPO.answers / design.group;
  const shots: GrpoShot[] = [];
  for (let step = 0; step <= design.steps; step++) {
    const habits = habitsOf(theta);
    const groups = Array.from({ length: questions }, () => answerGroup(drawSum(design.level, random), habits, design, random));
    const accepted = groups.map((g) => g.attempts.filter((a) => a.accepted).length);
    shots.push({
      step,
      habits,
      ...testHabits(habits),
      accepted: accepted.reduce((a, b) => a + b, 0) / GRPO.answers,
      all: accepted.filter((n) => n === design.group).length / questions,
      none: accepted.filter((n) => n === 0).length / questions,
      group: groups[0]!,
    });
    for (const { attempts } of groups)
      for (const a of attempts) if (a.advantage) habitGradient(a, habits).forEach((g, k) => (theta[k]! += (GRPO.rate * a.advantage * g) / GRPO.answers));
  }
  return shots;
}

export const GRPO_RUNS = 6;
/** The same design with other questions and other luck. */
export function tryGrpo(design: GrpoDesign, from = 100, runs = GRPO_RUNS): { right: number; worst: number; tokens: number } {
  const ends = Array.from({ length: runs }, (_, i) => runGrpo(design, from + i).at(-1)!);
  const rights = ends.map((e) => e.right);
  return { right: rights.reduce((a, b) => a + b, 0) / runs, worst: Math.min(...rights), tokens: ends.reduce((a, e) => a + e.tokens, 0) / runs };
}
