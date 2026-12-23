import { gaussian, seededRandom } from "../random.js";

/**
 * A diffusion model small enough to solve exactly.
 *
 * The "data" is a mixture of round Gaussian blobs in 2D. Noise is mixed in along the
 * rectified-flow path x_t = (1 − t)·x₀ + t·ε, with t = 1 pure noise and t = 0 data.
 * For this target the ideal denoiser output, the velocity E[ε − x₀ | x_t], has a closed form,
 * so no network is trained and nothing is approximated except the sampler's step size.
 */
export interface Blob {
  readonly x: number;
  readonly y: number;
  readonly weight: number;
}

export interface ToyTarget {
  readonly blobs: readonly Blob[];
  /** Standard deviation of every blob. */
  readonly sigma: number;
}

/** Exact velocity field of the noised mixture at point (x, y) and time t. */
export function toyVelocity(x: number, y: number, t: number, target: ToyTarget): [number, number] {
  const a = 1 - t;
  const var0 = target.sigma * target.sigma;
  // Each blob, noised to time t, is a Gaussian with mean a·μ and variance a²σ² + t².
  const variance = Math.max(a * a * var0 + t * t, 1e-12);
  const logs = target.blobs.map((b) => {
    const dx = x - a * b.x;
    const dy = y - a * b.y;
    return Math.log(b.weight) - (dx * dx + dy * dy) / (2 * variance);
  });
  const peak = Math.max(...logs);
  const weights = logs.map((l) => Math.exp(l - peak));
  const total = weights.reduce((s, w) => s + w, 0);
  let vx = 0;
  let vy = 0;
  target.blobs.forEach((b, k) => {
    const r = weights[k]! / total; // posterior probability that this point came from blob k
    const dx = x - a * b.x;
    const dy = y - a * b.y;
    // Within one blob: E[ε | x_t] = (t / var)·d and E[x₀ | x_t] = μ + (a·σ² / var)·d.
    const noise = t / variance;
    const clean = (a * var0) / variance;
    vx += r * (noise * dx - (b.x + clean * dx));
    vy += r * (noise * dy - (b.y + clean * dy));
  });
  return [vx, vy];
}

export interface ToyRunOptions {
  /** What the model generates with no prompt. */
  readonly target: ToyTarget;
  /** What it generates with the prompt; omit for unconditional sampling. */
  readonly condition?: ToyTarget;
  /** Classifier-free guidance scale. Used only with `condition`. */
  readonly scale?: number;
  readonly steps: number;
  readonly count: number;
  readonly seed: number;
  /** Euler (default) uses one velocity per step; Heun averages two. */
  readonly method?: ToyMethod;
}

export type ToyMethod = "euler" | "heun";

export interface ToyRun {
  /** Time before each frame: 1 (noise) down to 0 (data). */
  readonly times: readonly number[];
  /** frames[i] holds x, y pairs for every point after i sampler steps. */
  readonly frames: readonly Float64Array[];
  /** Velocity evaluations per point: steps, × 2 with guidance, × 2 with Heun. */
  readonly evaluations: number;
}

/** The velocity the sampler follows: the plain field, or the guided combination when there is a condition. */
export function guidedVelocity(x: number, y: number, t: number, target: ToyTarget, condition?: ToyTarget, scale = 1): [number, number] {
  const [vx, vy] = toyVelocity(x, y, t, target);
  if (!condition) return [vx, vy];
  const [cx, cy] = toyVelocity(x, y, t, condition);
  return [vx + scale * (cx - vx), vy + scale * (cy - vy)];
}

/** Euler or Heun sampler on a uniform time grid, with optional classifier-free guidance. */
export function runToy({ target, condition, scale = 1, steps, count, seed, method = "euler" }: ToyRunOptions): ToyRun {
  if (!Number.isInteger(steps) || steps < 1) throw new RangeError(`steps must be a positive integer (got ${steps})`);
  if (!Number.isInteger(count) || count < 1) throw new RangeError(`count must be a positive integer (got ${count})`);
  const random = seededRandom(seed);
  let current = new Float64Array(count * 2);
  for (let i = 0; i < current.length; i++) current[i] = gaussian(random);
  const frames = [current];
  const times = [1];
  const dt = 1 / steps;
  for (let step = 0; step < steps; step++) {
    const t = 1 - step * dt;
    const next = new Float64Array(count * 2);
    for (let i = 0; i < count; i++) {
      const x = current[2 * i]!;
      const y = current[2 * i + 1]!;
      let [vx, vy] = guidedVelocity(x, y, t, target, condition, scale);
      if (method === "heun") {
        const [wx, wy] = guidedVelocity(x - dt * vx, y - dt * vy, t - dt, target, condition, scale);
        vx = (vx + wx) / 2;
        vy = (vy + wy) / 2;
      }
      next[2 * i] = x - dt * vx;
      next[2 * i + 1] = y - dt * vy;
    }
    current = next;
    frames.push(current);
    times.push(1 - (step + 1) * dt);
  }
  return { times, frames, evaluations: steps * (condition ? 2 : 1) * (method === "heun" ? 2 : 1) };
}

/** Share of points within `radius` of any blob centre. */
export function landedShare(frame: Float64Array, target: ToyTarget, radius: number): number {
  let inside = 0;
  const count = frame.length / 2;
  for (let i = 0; i < count; i++) {
    const x = frame[2 * i]!;
    const y = frame[2 * i + 1]!;
    if (target.blobs.some((b) => Math.hypot(x - b.x, y - b.y) <= radius)) inside++;
  }
  return inside / count;
}

/** Root-mean-square distance between matching points of two frames. */
export function frameDistance(a: Float64Array, b: Float64Array): number {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += (a[i]! - b[i]!) ** 2;
  return Math.sqrt(total / (a.length / 2));
}
