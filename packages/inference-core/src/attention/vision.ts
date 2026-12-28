import { seededRandom } from "../random.js";

/*
 * How a picture becomes tokens. A boarding pass is drawn with a large gate number and 80 small digits. It is shrunk,
 * cut into patches, and every patch goes through one linear projection, learned here as the main components of many
 * patches. Then neighbours may be merged. What the tokens still hold is measured: a linear readout is fitted by least
 * squares on some pictures and tested on others.
 */

/** The picture as it was taken, in pixels a side. */
export const PICTURE = 192;
/** Without tiles, the encoder takes the picture as it is. Tiles have this side. */
export const TILE = 96;
export const COLUMNS = 20;
export const ROWS = 4;
const CELL = 8;
const PRINT = { x: 16, y: 144 };
const GATE = { x: 20, y: 24, scale: 14, next: 84 };
/** What the text model of this toy takes as one token. */
export const TOKEN_WIDTH = 64;

export type Side = 64 | 96 | 192;
export type Patch = 4 | 8 | 16;
export type Merge = "none" | "average" | "stack";
/** The whole picture at once, in tiles of 96 pixels, or in tiles with a small overview. Only matters for 192 pixels. */
export type Views = "whole" | "tiles" | "both";
export interface VisionDesign {
  readonly side: Side;
  readonly patch: Patch;
  readonly merge: Merge;
  /** Numbers that each patch is turned into. */
  readonly numbers: number;
  readonly views: Views;
}

const FONT: Readonly<Record<string, readonly string[]>> = {
  "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
  "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
  G: ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
  A: ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
  T: ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
  E: ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
};

export interface Pass {
  readonly pixels: Float32Array;
  /** The two large digits. */
  readonly gate: readonly [number, number];
  /** ROWS × COLUMNS digits, row by row. */
  readonly print: readonly number[];
}

export function drawPass(random: () => number): Pass {
  const pixels = new Float32Array(PICTURE * PICTURE);
  const int = (n: number) => Math.floor(random() * n);
  const put = (glyph: string, x: number, y: number, scale: number) =>
    FONT[glyph]!.forEach((row, r) => {
      for (let c = 0; c < 5; c++)
        if (row[c] === "1") for (let v = 0; v < scale; v++) pixels.fill(1, (y + r * scale + v) * PICTURE + x + c * scale, (y + r * scale + v) * PICTURE + x + (c + 1) * scale);
    });
  [..."GATE"].forEach((g, i) => put(g, 16 + i * 6, 8, 1));
  const gate = [int(10), int(10)] as const;
  const [gx, gy] = [GATE.x + int(6), GATE.y + int(6)];
  gate.forEach((digit, i) => put(String(digit), gx + i * GATE.next, gy, GATE.scale));
  const print = Array.from({ length: ROWS * COLUMNS }, (_, i) => {
    const digit = int(10);
    put(String(digit), PRINT.x + (i % COLUMNS) * CELL + 1 + int(2), PRINT.y + Math.floor(i / COLUMNS) * CELL + int(2), 1);
    return digit;
  });
  // A photo is never clean.
  for (let i = 0; i < pixels.length; i++) pixels[i]! += (random() - 0.5) * 0.4;
  return { pixels, gate, print };
}

/** Every new pixel is the average of the ones it replaces. */
export function shrink(pixels: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return pixels;
  const f = from / to;
  const out = new Float32Array(to * to);
  for (let y = 0; y < from; y++) for (let x = 0; x < from; x++) out[Math.floor(y / f) * to + Math.floor(x / f)]! += pixels[y * from + x]!;
  for (let i = 0; i < out.length; i++) out[i]! /= f * f;
  return out;
}

/** What the encoder gets to see at once: a square of the shrunk picture. */
export interface View {
  readonly x: number;
  readonly y: number;
  /** Pixels a side, of the picture shrunk to `of` pixels. */
  readonly side: number;
  readonly of: number;
  readonly overview: boolean;
}

export function viewsOf({ side, views }: VisionDesign): View[] {
  if (side <= TILE || views === "whole") return [{ x: 0, y: 0, side, of: side, overview: false }];
  const tiles: View[] = [0, 1, 2, 3].map((i) => ({ x: (i % 2) * TILE, y: Math.floor(i / 2) * TILE, side: TILE, of: side, overview: false }));
  return views === "both" ? [...tiles, { x: 0, y: 0, side: TILE, of: TILE, overview: true }] : tiles;
}

export interface VisionCost {
  readonly patches: number;
  readonly tokens: number;
  /** Numbers in one token. */
  readonly width: number;
  /** In the encoder, every patch of a view looks at every other: this many pairs in each layer. */
  readonly pairs: number;
}

export function visionCost(design: VisionDesign): VisionCost {
  const each = viewsOf(design).map((v) => (v.side / design.patch) ** 2);
  const patches = each.reduce((a, b) => a + b, 0);
  return { patches, tokens: design.merge === "none" ? patches : patches / 4, width: design.numbers * (design.merge === "stack" ? 4 : 1), pairs: each.reduce((a, b) => a + b * b, 0) };
}

/* ── The projection ──────────────────────────────────────────────────── */

const TRAIN = 120;
const TEST = 80;

interface Pictures {
  readonly train: readonly Pass[];
  readonly test: readonly Pass[];
  readonly small: Map<Pass, Map<number, Float32Array>>;
}
const sets = new Map<number, Pictures>();
function pictures(seed: number): Pictures {
  let set = sets.get(seed);
  if (!set) {
    const random = seededRandom(seed);
    sets.set(seed, (set = { train: Array.from({ length: TRAIN }, () => drawPass(random)), test: Array.from({ length: TEST }, () => drawPass(random)), small: new Map() }));
  }
  return set;
}
/** One of the pictures that the readout was not fitted on. */
export const testPass = (index: number, seed = 1): Pass => pictures(seed).test[index % TEST]!;

function shrunk(set: Pictures, pass: Pass, side: number): Float32Array {
  if (side === PICTURE) return pass.pixels;
  let sizes = set.small.get(pass);
  if (!sizes) set.small.set(pass, (sizes = new Map()));
  let s = sizes.get(side);
  if (!s) sizes.set(side, (s = shrink(pass.pixels, PICTURE, side)));
  return s;
}

export interface Projection {
  readonly mean: Float64Array;
  /** One row of patch × patch weights for each number, the most telling first. */
  readonly rows: readonly Float64Array[];
}

const MOST = 32;
const projections = new Map<string, Projection>();
/** The best linear projection there is for getting the patches back: their main components. */
function projection(set: Pictures, seed: number, { side, patch, views }: VisionDesign): Projection {
  const over = side === PICTURE && views === "both";
  const key = `${seed} ${side} ${patch} ${over}`;
  let p = projections.get(key);
  if (!p) projections.set(key, (p = fitProjection(set, over ? [side, TILE] : [side], patch)));
  return p;
}
function fitProjection(set: Pictures, sides: readonly number[], patch: number): Projection {
  const size = patch * patch;
  const random = seededRandom(7);
  const samples: Float64Array[] = [];
  for (let i = 0; i < 1200; i++) {
    const side = sides[i % sides.length]!;
    const from = shrunk(set, set.train[i % 60]!, side);
    const n = side / patch;
    const [px, py] = [Math.floor(random() * n) * patch, Math.floor(random() * n) * patch];
    const v = new Float64Array(size);
    for (let y = 0; y < patch; y++) for (let x = 0; x < patch; x++) v[y * patch + x] = from[(py + y) * side + px + x]!;
    samples.push(v);
  }
  const mean = new Float64Array(size);
  for (const v of samples) for (let i = 0; i < size; i++) mean[i]! += v[i]! / samples.length;
  const c = new Float64Array(size * size);
  for (const v of samples) {
    for (let i = 0; i < size; i++) v[i]! -= mean[i]!;
    for (let i = 0; i < size; i++) {
      const a = v[i]!;
      for (let j = 0; j <= i; j++) c[i * size + j]! += a * v[j]!;
    }
  }
  for (let i = 0; i < size; i++) for (let j = 0; j < i; j++) c[j * size + i] = c[i * size + j]!;
  // Subspace iteration: multiply, then make the rows perpendicular again.
  const count = Math.min(MOST, size);
  let rows = Array.from({ length: count }, () => Float64Array.from({ length: size }, () => random() - 0.5));
  for (let round = 0; round < 14; round++) {
    rows = rows.map((r) => {
      const out = new Float64Array(size);
      for (let i = 0; i < size; i++) {
        const a = r[i]!;
        for (let j = 0; j < size; j++) out[j]! += a * c[i * size + j]!;
      }
      return out;
    });
    rows.forEach((r, k) => {
      for (let j = 0; j < k; j++) {
        const o = rows[j]!;
        const d = dot(r, o);
        for (let i = 0; i < size; i++) r[i]! -= d * o[i]!;
      }
      const l = Math.sqrt(dot(r, r)) || 1;
      for (let i = 0; i < size; i++) r[i]! /= l;
    });
  }
  return { mean, rows };
}
function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
}

/* ── From a picture to its tokens ────────────────────────────────────── */

export interface ViewTokens {
  readonly view: View;
  /** Tokens a side. */
  readonly across: number;
  readonly width: number;
  /** across × across tokens with `width` numbers each. */
  readonly values: Float32Array;
}

function encode(from: Float32Array, view: View, design: VisionDesign, p: Projection): ViewTokens {
  const { patch, merge } = design;
  const numbers = Math.min(design.numbers, p.rows.length);
  const n = view.side / patch;
  const step = merge === "none" ? 1 : 2;
  const across = n / step;
  const width = numbers * (merge === "stack" ? 4 : 1);
  const values = new Float32Array(across * across * width);
  const cut = new Float64Array(patch * patch);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      for (let y = 0; y < patch; y++) {
        const start = (view.y + r * patch + y) * view.of + view.x + c * patch;
        for (let x = 0; x < patch; x++) cut[y * patch + x] = from[start + x]! - p.mean[y * patch + x]!;
      }
      const token = (Math.floor(r / step) * across + Math.floor(c / step)) * width;
      const at = merge === "stack" ? token + ((r % 2) * 2 + (c % 2)) * numbers : token;
      for (let k = 0; k < numbers; k++) values[at + k]! += dot(cut, p.rows[k]!) * (merge === "average" ? 0.25 : 1);
    }
  return { view, across, width, values };
}

/** The picture as well as the tokens allow to draw it: the projection, backwards. */
function decode(t: ViewTokens, design: VisionDesign, p: Projection): Float32Array {
  const { patch, merge } = design;
  const { side } = t.view;
  const numbers = Math.min(design.numbers, p.rows.length);
  const step = merge === "none" ? 1 : 2;
  const out = new Float32Array(side * side);
  for (let r = 0; r < side / patch; r++)
    for (let c = 0; c < side / patch; c++) {
      const token = (Math.floor(r / step) * t.across + Math.floor(c / step)) * t.width;
      const at = merge === "stack" ? token + ((r % 2) * 2 + (c % 2)) * numbers : token;
      for (let y = 0; y < patch; y++)
        for (let x = 0; x < patch; x++) {
          let v = p.mean[y * patch + x]!;
          for (let k = 0; k < numbers; k++) v += t.values[at + k]! * p.rows[k]![y * patch + x]!;
          out[(r * patch + y) * side + c * patch + x] = v;
        }
    }
  return out;
}

/* ── What can still be read ──────────────────────────────────────────── */

/** Solve A x = b for many b at once. A is symmetric and positive, and is overwritten. b: rows × columns. */
function solve(a: Float64Array, n: number, b: Float64Array, columns: number): void {
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < j; k++) {
      const f = a[j * n + k]!;
      if (f) for (let i = j; i < n; i++) a[i * n + j]! -= a[i * n + k]! * f;
    }
    const d = Math.sqrt(a[j * n + j]!);
    for (let i = j; i < n; i++) a[i * n + j]! /= d;
  }
  for (let c = 0; c < columns; c++) {
    for (let i = 0; i < n; i++) {
      let s = b[i * columns + c]!;
      for (let k = 0; k < i; k++) s -= a[i * n + k]! * b[k * columns + c]!;
      b[i * columns + c] = s / a[i * n + i]!;
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i * columns + c]!;
      for (let k = i + 1; k < n; k++) s -= a[k * n + i]! * b[k * columns + c]!;
      b[i * columns + c] = s / a[i * n + i]!;
    }
  }
}

const best = (scores: ArrayLike<number>) => {
  let k = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i]! > scores[k]!) k = i;
  return k;
};

/** Which tokens of a view cover a cell of the small print: those that hold any part of it. */
export function tokensOver(cell: number, view: View, across: number): number[] {
  const scale = view.of / PICTURE;
  const token = view.side / across;
  const [x, y] = [(PRINT.x + (cell % COLUMNS) * CELL) * scale - view.x, (PRINT.y + Math.floor(cell / COLUMNS) * CELL) * scale - view.y];
  const end = CELL * scale - 1e-6;
  if (x < 0 || y < 0 || x >= view.side || y >= view.side) return [];
  const out: number[] = [];
  for (let r = Math.floor(y / token); r <= Math.floor((y + end) / token); r++) for (let c = Math.floor(x / token); c <= Math.floor((x + end) / token); c++) out.push(r * across + c);
  return out;
}

export interface VisionResult {
  /** Share of the small digits and of the gate numbers that are read right on new pictures. */
  readonly print: number;
  readonly gate: number;
  /** What it reads on every test picture. */
  readonly reads: readonly { readonly print: readonly number[]; readonly gate: readonly [number, number] }[];
}

const results = new Map<string, VisionResult>();
const resultKey = (d: VisionDesign, seed: number) => [d.side, d.patch, d.merge, d.numbers, d.side === PICTURE ? d.views : "", seed].join(" ");
export const knownResult = (design: VisionDesign, seed = 1): VisionResult | undefined => results.get(resultKey(design, seed));
export function readPictures(design: VisionDesign, seed = 1): VisionResult {
  const work = readInSteps(design, seed);
  for (;;) {
    const step = work.next();
    if (step.done) return step.value;
  }
}

/** The same in many small steps, so that a page can stay smooth while it waits. */
export function* readInSteps(design: VisionDesign, seed = 1): Generator<void, VisionResult> {
  const key = resultKey(design, seed);
  let r = results.get(key);
  if (!r) results.set(key, (r = yield* measure(design, seed)));
  return r;
}

function* measure(design: VisionDesign, seed: number): Generator<void, VisionResult> {
  const set = pictures(seed);
  const p = projection(set, seed, design);
  const views = viewsOf(design);
  const all = [...set.train, ...set.test];
  const small = views.findIndex((v) => v.overview);
  // The upper tiles have no small print. If there is an overview, nobody asks them.
  const asked = (v: View) => small < 0 || v.overview || v.y > 0;
  const tokens: (ViewTokens | null)[][] = [];
  for (const pass of all) {
    tokens.push(views.map((v) => (asked(v) ? encode(shrunk(set, pass, v.of), v, design, p) : null)));
    yield;
  }
  const across = views.map((v) => v.side / design.patch / (design.merge === "none" ? 1 : 2));
  const width = tokens[0]!.find((t) => t)!.width;

  // The small print: the same readout wherever a digit lies in the same way over its tokens.
  const groups = new Map<string, { view: number; over: number[]; cell: number }[]>();
  for (let cell = 0; cell < ROWS * COLUMNS; cell++) {
    const view = views.findIndex((v, i) => !v.overview && tokensOver(cell, v, across[i]!).length > 0);
    const v = views[view]!;
    const over = tokensOver(cell, v, across[view]!);
    const size = (v.side / across[view]!) * (PICTURE / v.of);
    const key = `${over.length} ${(PRINT.x + (cell % COLUMNS) * CELL) % size} ${(PRINT.y + Math.floor(cell / COLUMNS) * CELL) % size}`;
    groups.set(key, [...(groups.get(key) ?? []), { view, over, cell }]);
  }
  const reads = set.test.map(() => ({ print: new Array<number>(ROWS * COLUMNS).fill(0), gate: [0, 0] as readonly [number, number] }));
  for (const cells of groups.values()) {
    const dims = cells[0]!.over.length * width + 1;
    const x = new Float64Array(dims);
    const load = (picture: number, { view, over }: { view: number; over: number[] }) => {
      const { values } = tokens[picture]![view]!;
      over.forEach((t, i) => {
        for (let k = 0; k < width; k++) x[i * width + k] = values[t * width + k]!;
      });
      x[dims - 1] = 1;
    };
    const a = new Float64Array(dims * dims);
    const b = new Float64Array(dims * 10);
    for (let i = 0; i < TRAIN; i++) {
      if (i % 8 === 0) yield;
      for (const place of cells) {
        load(i, place);
        const digit = all[i]!.print[place.cell]!;
        for (let r = 0; r < dims; r++) {
          const v = x[r]!;
          for (let c = 0; c <= r; c++) a[r * dims + c]! += v * x[c]!;
          b[r * 10 + digit]! += v;
        }
      }
    }
    for (let r = 0; r < dims; r++) a[r * dims + r]! += 1;
    yield;
    solve(a, dims, b, 10);
    const scores = new Float64Array(10);
    for (let i = 0; i < TEST; i++)
      for (const place of cells) {
        load(TRAIN + i, place);
        scores.fill(0);
        for (let r = 0; r < dims; r++) for (let d = 0; d < 10; d++) scores[d]! += x[r]! * b[r * 10 + d]!;
        reads[i]!.print[place.cell] = best(scores);
      }
  }

  // The gate: from all tokens of one view. Nothing here puts two views together again.
  let gate = -1;
  for (const v of small >= 0 ? [small] : views.map((_, i) => i)) {
    const guess = yield* readGate(all, tokens.map((t) => coarse(t[v]!)));
    const right = share(set.test, (pass, i) => pass.gate.every((d, k) => d === guess[i]![k]));
    if (right > gate) {
      gate = right;
      guess.forEach((g, i) => (reads[i]!.gate = g));
    }
  }
  const right = reads.reduce((s, r, i) => s + r.print.filter((d, c) => d === set.test[i]!.print[c]).length, 0);
  return { print: right / (TEST * ROWS * COLUMNS), gate, reads };
}
const share = <T>(list: readonly T[], ok: (x: T, i: number) => boolean) => list.filter(ok).length / list.length;

/** For a large thing, a reader need not look at every token: neighbours are averaged down to 8 × 8. */
function coarse({ across, width, values }: ViewTokens): Float32Array {
  if (across <= 8) return values;
  const f = Math.ceil(across / 8);
  const n = Math.ceil(across / f);
  const out = new Float32Array(n * n * width);
  for (let r = 0; r < across; r++) for (let c = 0; c < across; c++) for (let k = 0; k < width; k++) out[(Math.floor(r / f) * n + Math.floor(c / f)) * width + k]! += values[(r * across + c) * width + k]! / (f * f);
  return out;
}

/** Least squares again, but with one unknown per picture instead of one per number, since there are fewer pictures. */
function* readGate(all: readonly Pass[], seen: readonly Float32Array[]): Generator<void, [number, number][]> {
  const like = (a: Float32Array, b: Float32Array) => {
    let s = 1;
    for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
    return s;
  };
  const a = new Float64Array(TRAIN * TRAIN);
  const b = new Float64Array(TRAIN * 20);
  for (let i = 0; i < TRAIN; i++) {
    if (i % 8 === 0) yield;
    for (let j = 0; j <= i; j++) a[i * TRAIN + j] = like(seen[i]!, seen[j]!);
    a[i * TRAIN + i]! += 1;
    all[i]!.gate.forEach((d, k) => (b[i * 20 + k * 10 + d] = 1));
  }
  solve(a, TRAIN, b, 20);
  const out: [number, number][] = [];
  for (const s of seen.slice(TRAIN)) {
    if (out.length % 8 === 0) yield;
    const scores = new Float64Array(20);
    for (let i = 0; i < TRAIN; i++) {
      const l = like(s, seen[i]!);
      for (let d = 0; d < 20; d++) scores[d]! += l * b[i * 20 + d]!;
    }
    out.push([best(scores.subarray(0, 10)), best(scores.subarray(10))]);
  }
  return out;
}

/* ── One picture, step by step, to look at ───────────────────────────── */

export interface VisionLook {
  readonly pass: Pass;
  readonly projection: Projection;
  readonly views: readonly { readonly pixels: Float32Array; readonly tokens: ViewTokens; readonly back: Float32Array }[];
}

export function lookAt(design: VisionDesign, index: number, seed = 1): VisionLook {
  const set = pictures(seed);
  const pass = testPass(index, seed);
  const p = projection(set, seed, design);
  return {
    pass,
    projection: p,
    views: viewsOf(design).map((view) => {
      const from = shrunk(set, pass, view.of);
      const tokens = encode(from, view, design, p);
      const pixels = new Float32Array(view.side * view.side);
      for (let y = 0; y < view.side; y++) pixels.set(from.subarray((view.y + y) * view.of + view.x, (view.y + y) * view.of + view.x + view.side), y * view.side);
      return { pixels, tokens, back: decode(tokens, design, p) };
    }),
  };
}

/** Tokens of a real model: the picture is cut into patches, and `merge` × `merge` of them become one token. */
export const tokensForPicture = (width: number, height: number, patch: number, merge = 1) => Math.ceil(width / (patch * merge)) * Math.ceil(height / (patch * merge));
