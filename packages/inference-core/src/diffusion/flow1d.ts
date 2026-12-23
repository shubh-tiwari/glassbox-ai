import { gaussian, seededRandom } from "../random.js";
import { toyVelocity } from "./toy.js";

/**
 * A diffusion model on one-dimensional data, trained by stochastic gradient descent.
 * The model is a table: one predicted velocity for each (time, position) cell.
 */
export const FLOW_GRID = { xMin: -3.5, xMax: 3.5, columns: 35, rows: 20 } as const;

export interface Data1d {
  readonly blobs: readonly { readonly centre: number; readonly weight: number }[];
  readonly sigma: number;
}

export interface FlowExample {
  readonly data: number;
  readonly noise: number;
  readonly t: number;
  /** (1 − t)·data + t·noise: all the model is shown, together with t. */
  readonly x: number;
  /** noise − data: what it must predict. */
  readonly target: number;
}

export function drawFlowExample(random: () => number, { blobs, sigma }: Data1d): FlowExample {
  const u = random();
  let total = 0;
  let centre = blobs[blobs.length - 1]!.centre;
  for (const b of blobs) {
    total += b.weight;
    if (u < total) {
      centre = b.centre;
      break;
    }
  }
  const data = centre + sigma * gaussian(random);
  const noise = gaussian(random);
  const t = random();
  return { data, noise, t, x: (1 - t) * data + t * noise, target: noise - data };
}

const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);

/** Index into the table of the cell covering (x, t). */
export function flowCell(x: number, t: number): number {
  const { xMin, xMax, columns, rows } = FLOW_GRID;
  const column = clamp(Math.trunc(((x - xMin) / (xMax - xMin)) * columns), columns - 1);
  return clamp(Math.trunc(t * rows), rows - 1) * columns + column;
}

export interface FlowTraining {
  /** examples[i] and tables[i]: how many examples snapshot i has seen, and its table. */
  readonly examples: readonly number[];
  readonly tables: readonly Float64Array[];
}

/** SGD, one example at a time, from an all-zero table. Keeps a copy of the table every `every` examples. */
export function trainFlow(data: Data1d, examples: number, learningRate: number, seed: number, every = examples): FlowTraining {
  const random = seededRandom(seed);
  const table = new Float64Array(FLOW_GRID.columns * FLOW_GRID.rows);
  const seen = [0];
  const tables = [table.slice()];
  for (let i = 1; i <= examples; i++) {
    const { x, t, target } = drawFlowExample(random, data);
    const c = flowCell(x, t);
    table[c]! -= learningRate * (table[c]! - target);
    if (i % every === 0) {
      seen.push(i);
      tables.push(table.slice());
    }
  }
  return { examples: seen, tables };
}

/** Mean squared error on fresh examples. */
export function flowLoss(table: Float64Array, data: Data1d, count: number, seed: number): number {
  const random = seededRandom(seed);
  let total = 0;
  for (let i = 0; i < count; i++) {
    const e = drawFlowExample(random, data);
    total += (table[flowCell(e.x, e.t)]! - e.target) ** 2;
  }
  return total / count;
}

/** The perfect prediction: the average of (noise − data) over everything that could have produced x at time t. */
export const exactFlow = (x: number, t: number, data: Data1d): number =>
  toyVelocity(x, 0, t, { blobs: data.blobs.map((b) => ({ x: b.centre, y: 0, weight: b.weight })), sigma: data.sigma })[0];

/** Loss of the perfect prediction on the same examples flowLoss uses. No model can do better on average. */
export function flowFloor(data: Data1d, count: number, seed: number): number {
  const random = seededRandom(seed);
  let total = 0;
  for (let i = 0; i < count; i++) {
    const e = drawFlowExample(random, data);
    total += (exactFlow(e.x, e.t, data) - e.target) ** 2;
  }
  return total / count;
}

/** Generate `count` points: paths[i] holds the position of point i before each step and at the end. */
export function sampleFlow(table: Float64Array, count: number, steps: number, seed: number): number[][] {
  const random = seededRandom(seed);
  const dt = 1 / steps;
  return Array.from({ length: count }, () => {
    const path = [gaussian(random)];
    for (let i = 0; i < steps; i++) path.push(path[i]! - dt * table[flowCell(path[i]!, 1 - i * dt - dt / 2)]!);
    return path;
  });
}
