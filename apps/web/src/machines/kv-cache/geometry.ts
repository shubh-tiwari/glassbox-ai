/** Static parts of the KV cache machine, computed once at module load. */
import {
  circleRing,
  corners,
  cylinder,
  insetPlan,
  knurl,
  onTop,
  pathOf,
  planOutline,
  sideArc,
  sideRing,
  sideSeam,
  slabOf,
  topTicks,
  type Flat,
  type Plan,
  type SolidPaths,
} from "../kit/iso-kit";
import {
  BASE,
  BASE_H,
  CAB,
  CAB_FACE,
  CAB_TOP,
  CAP_H,
  COL_PITCH,
  COLS,
  DETENT_FROM,
  DETENT_SPAN,
  DIAL_H,
  DIAL_R,
  DRAWER_H,
  DRAWER_MARGIN_X,
  DRAWER_MARGIN_Z,
  DRAWER_PROUD,
  DRAWER_W,
  END_TOP,
  FLOOR_TOP,
  FLOOR_Z,
  FOOT_H,
  FRONT_WALL_X,
  FULL_SCALE,
  KNOB_C,
  KNOB_H,
  KNOB_R,
  P,
  PLINTH_H,
  ROD_R,
  ROD_Z,
  ROW_PITCH,
  ROWS,
  RUNNER_H,
  SIDE_TOP,
  SLOTS,
  STACK_X0,
  TRAY_HALF,
  TRAY_X0,
  TRAY_X1,
  WALL,
  at,
  slotOrigin,
} from "./view";

const solid = (plan: Plan, z: number, h: number, steps = 4, bevel = 0) => slabOf(plan, z, h, P, steps, bevel);
const join = (paths: string[]) => paths.join("");

/** A closed rectangle on the vertical plane y = const. */
const onFaceY = (y: number, x0: number, x1: number, z0: number, z1: number) =>
  pathOf([at([x0, y, z0]), at([x1, y, z0]), at([x1, y, z1]), at([x0, y, z1])], true);

/** A closed rectangle on the vertical plane x = const. */
const onFaceX = (x: number, y0: number, y1: number, z0: number, z1: number) =>
  pathOf([at([x, y0, z0]), at([x, y1, z0]), at([x, y1, z1]), at([x, y0, z1])], true);

/* ── Bench ─────────────────────────────────────────────────────────── */

const FEET = corners(BASE, 20);
const BASE_SCREWS = corners(BASE, 8);
const LABEL: Plan = { x: BASE.x + 16, y: BASE.y + BASE.d - 17, w: 62, d: 11, r: 2 };

export const BENCH = {
  halo: solid(BASE, -BASE_H - FOOT_H, BASE_H).fill,
  feet: FEET.map(([x, y]) => [
    cylinder(x, y, 7, -BASE_H - FOOT_H, 1.6, P, 28),
    cylinder(x, y, 5.4, -BASE_H - FOOT_H + 1.6, FOOT_H - 1.6, P, 28),
  ]),
  slab: solid(BASE, -BASE_H, BASE_H, 8, 1.6),
  groove: planOutline(insetPlan(BASE, 4.5), 0, P),
  screws: BASE_SCREWS.map(([x, y]) => at([x, y, 0])),
  screwRings: join(BASE_SCREWS.map(([x, y]) => onTop(circleRing(x, y, 2.2, 16), 0, P, true))),
  label: solid(LABEL, 0, 0.8, 4),
  labelLine: planOutline(insetPlan(LABEL, 1.6), 0.8, P),
  labelScrews: [at([LABEL.x + 3.6, LABEL.y + LABEL.d / 2, 0.8]), at([LABEL.x + LABEL.w - 3.6, LABEL.y + LABEL.d / 2, 0.8])],
  labelRule: join([0, 1, 2].map((row) => onTop([[LABEL.x + 8, LABEL.y + 3.4 + row * 2.1], [LABEL.x + [48, 34, 42][row]!, LABEL.y + 3.4 + row * 2.1]], 0.8, P))),
};

/* ── Cabinet: 64 drawers, one per batch slot ──────────────────────── */

const PLINTH: Plan = insetPlan(CAB, 3);
const CAP: Plan = { x: CAB.x - 3, y: CAB.y - 3, w: CAB.w + 6, d: CAB.d + 6, r: 3 };
const SIDE_X = CAB.x + CAB.w;

function faceFrame() {
  const lines: string[] = [];
  const zLow = PLINTH_H;
  for (let col = 1; col < COLS; col++) {
    const x = CAB.x + DRAWER_MARGIN_X + col * COL_PITCH;
    lines.push(pathOf([at([x, CAB_FACE, zLow]), at([x, CAB_FACE, CAB_TOP])]));
  }
  for (let row = 1; row < ROWS; row++) {
    const z = PLINTH_H + DRAWER_MARGIN_Z + row * ROW_PITCH;
    // A rail seam wraps the visible corner and ends on the body's silhouette, like a weld line.
    lines.push(sideSeam(CAB, z, P, 3));
  }
  return join(lines);
}

const SIDE_SCREWS = [CAB.y + 6, CAB.y + CAB.d - 6].flatMap((y) => [18, 48, 78].map((z) => at([SIDE_X, y, z])));

export const CABINET = {
  halo: solid(CAB, 0, 4).fill,
  plinth: solid(PLINTH, 0, PLINTH_H, 3),
  body: solid(CAB, PLINTH_H, CAB_TOP - PLINTH_H, 3, 0.8),
  frame: faceFrame(),
  cap: solid(CAP, CAB_TOP, CAP_H, 4, 1),
  capSeam: planOutline(insetPlan(CAP, 2.4), CAB_TOP + CAP_H, P),
  sideScrews: SIDE_SCREWS,
  sidePanel: onFaceX(SIDE_X, CAB.y + 3, CAB.y + CAB.d - 3, PLINTH_H + 4, CAB_TOP - 4),
};

export interface DrawerArt {
  readonly index: number;
  readonly front: SolidPaths;
  readonly pull: SolidPaths;
  readonly holder: string;
  readonly card: string;
  readonly pullDot: Flat;
}

function drawerArt(index: number): DrawerArt {
  const [x, z] = slotOrigin(index);
  const face = CAB_FACE + DRAWER_PROUD;
  const cx = x + DRAWER_W / 2;
  const top = z + DRAWER_H;
  return {
    index,
    front: solid({ x, y: CAB_FACE, w: DRAWER_W, d: DRAWER_PROUD, r: 0.5 }, z, DRAWER_H, 2),
    pull: solid({ x: cx - 2.4, y: face, w: 4.8, d: 1.3, r: 0.5 }, z + 2.2, 1.6, 2),
    holder: onFaceY(face, cx - 6, cx + 6, top - 5.2, top - 1.6),
    card: onFaceY(face + 0.05, cx - 5.2, cx + 5.2, top - 4.6, top - 2.2),
    pullDot: at([cx, face + 1.3, z + 3]),
  };
}

/** Slot 0 is the drawer standing on the bench, so the cabinet shows its empty opening. */
export const DRAWERS: readonly DrawerArt[] = Array.from({ length: SLOTS - 1 }, (_, i) => drawerArt(i + 1));

const [OPEN_X, OPEN_Z] = slotOrigin(0);
export const OPENING = {
  void: onFaceY(CAB_FACE, OPEN_X, OPEN_X + DRAWER_W, OPEN_Z, OPEN_Z + DRAWER_H),
  /* the opening's inner floor and left wall, seen 6 units deep */
  floor: pathOf([at([OPEN_X, CAB_FACE, OPEN_Z]), at([OPEN_X + DRAWER_W, CAB_FACE, OPEN_Z]), at([OPEN_X + DRAWER_W, CAB_FACE - 6, OPEN_Z]), at([OPEN_X, CAB_FACE - 6, OPEN_Z])], true),
  side: pathOf([at([OPEN_X, CAB_FACE, OPEN_Z]), at([OPEN_X, CAB_FACE - 6, OPEN_Z]), at([OPEN_X, CAB_FACE - 6, OPEN_Z + DRAWER_H]), at([OPEN_X, CAB_FACE, OPEN_Z + DRAWER_H])], true),
  rim: onFaceY(CAB_FACE, OPEN_X, OPEN_X + DRAWER_W, OPEN_Z, OPEN_Z + DRAWER_H),
};

/* ── The drawer on the bench ──────────────────────────────────────── */

const TRAY_W = TRAY_X1 - TRAY_X0;
const RUNNERS: Plan[] = [-18, 14].map((y) => ({ x: TRAY_X0 + 6, y, w: TRAY_W - 12, d: 4, r: 1 }));
const FLOOR: Plan = { x: TRAY_X0, y: -TRAY_HALF, w: TRAY_W, d: TRAY_HALF * 2, r: 2 };
const BACK: Plan = { x: TRAY_X0, y: -TRAY_HALF, w: 4, d: TRAY_HALF * 2, r: 1.5 };
const FRONT: Plan = { x: FRONT_WALL_X, y: -TRAY_HALF, w: 4, d: TRAY_HALF * 2, r: 1.5 };
const FAR: Plan = { x: TRAY_X0 + 2, y: -TRAY_HALF, w: TRAY_W - 4, d: WALL, r: 0.8 };
const NEAR: Plan = { x: TRAY_X0 + 2, y: TRAY_HALF - WALL, w: TRAY_W - 4, d: WALL, r: 0.8 };
const STRIP: Plan = { x: STACK_X0 - 2, y: TRAY_HALF - WALL + 0.4, w: FULL_SCALE + 4, d: 2.2, r: 0.4 };

/** 32 divisions over full scale; every 8th (each quarter of the range) is major. */
const RULE = topTicks(STACK_X0, STACK_X0 + FULL_SCALE, FULL_SCALE / 32, 8, STRIP.y + 0.2, SIDE_TOP + 0.5, [0.8, 1.7], P, "x");

const HANDLE_Z = 12;
const HANDLE_POSTS: Plan[] = [-9, 9].map((y) => ({ x: TRAY_X1, y: y - 1.3, w: 4.4, d: 2.6, r: 0.8 }));

export const TRAY = {
  halo: solid(insetPlan(FLOOR, -2), 0, 2).fill,
  runners: RUNNERS.map((plan) => solid(plan, 0, RUNNER_H, 2)),
  floor: solid(FLOOR, FLOOR_Z, FLOOR_TOP - FLOOR_Z, 4, 0.6),
  floorGroove: onTop([[STACK_X0, 0], [FRONT_WALL_X, 0]], FLOOR_TOP, P),
  back: solid(BACK, FLOOR_Z, END_TOP - FLOOR_Z, 3, 0.6),
  far: solid(FAR, FLOOR_Z, SIDE_TOP - FLOOR_Z, 2, 0.5),
  rod: solid({ x: STACK_X0, y: -ROD_R, w: FRONT_WALL_X - STACK_X0, d: ROD_R * 2, r: ROD_R - 0.1 }, ROD_Z - ROD_R, ROD_R * 2, 3),
  near: solid(NEAR, FLOOR_Z, SIDE_TOP - FLOOR_Z, 2, 0.5),
  strip: solid(STRIP, SIDE_TOP, 0.5, 2),
  ruleMinor: RULE.minor,
  ruleMajor: RULE.major,
  zero: onTop([[STACK_X0, STRIP.y + 0.2], [STACK_X0, STRIP.y + 2]], SIDE_TOP + 0.5, P),
  front: solid(FRONT, FLOOR_Z, END_TOP - FLOOR_Z, 3, 0.6),
  frontHolder: onFaceX(TRAY_X1, -8, 8, 17.4, 22.6),
  frontHolderCard: onFaceX(TRAY_X1 + 0.05, -7.2, 7.2, 18, 22),
  rodNut: sideRing([TRAY_X1, 0, ROD_Z], 2.2, "x", P, 16),
  rodNutDot: at([TRAY_X1, 0, ROD_Z]),
  handlePosts: HANDLE_POSTS.map((plan) => solid(plan, HANDLE_Z, 3, 2)),
  handleBar: solid({ x: TRAY_X1 + 4.4, y: -11, w: 2.2, d: 22, r: 1 }, HANDLE_Z - 0.4, 3.8, 3, 0.4),
  wallScrews: [TRAY_X0 + 2, FRONT_WALL_X + 2].flatMap((x) => [-TRAY_HALF + 6, TRAY_HALF - 6].map((y) => at([x, y, END_TOP]))),
};

/* ── Range knob ───────────────────────────────────────────────────── */

const [KX, KY] = KNOB_C;
const DETENT_R = DIAL_R - 2.8;
export const DETENTS = 11;

export const detentAngle = (index: number) => DETENT_FROM + (index / (DETENTS - 1)) * DETENT_SPAN;
const polar = (angle: number, r: number): [number, number] => [KX + Math.sin(angle) * r, KY - Math.cos(angle) * r];

export const KNOB = {
  halo: cylinder(KX, KY, DIAL_R + 1, 0, 1, P, 48).fill,
  dial: cylinder(KX, KY, DIAL_R, 0, DIAL_H, P, 64, 0.8),
  dialRing: onTop(circleRing(KX, KY, DIAL_R - 1.2, 64), DIAL_H, P, true),
  detents: Array.from({ length: DETENTS }, (_, i) => at([...polar(detentAngle(i), DETENT_R), DIAL_H])),
  collar: cylinder(KX, KY, KNOB_R + 1.2, DIAL_H, 1, P, 48),
  knob: cylinder(KX, KY, KNOB_R, DIAL_H + 1, KNOB_H, P, 56),
  knurl: knurl(KX, KY, KNOB_R, DIAL_H + 1, DIAL_H + 1 + KNOB_H - 1.6, 44, P),
  band: sideArc(KX, KY, KNOB_R, DIAL_H + 1 + KNOB_H - 1.6, P, 32),
  face: onTop(circleRing(KX, KY, KNOB_R - 1.4, 48), DIAL_H + 1 + KNOB_H, P, true),
};

export const KNOB_TOP = DIAL_H + 1 + KNOB_H;

/** The knob's pointer at a detent: a line across the knob face and a dot at its tip. */
export function pointerAt(angle: number) {
  const tip = polar(angle, KNOB_R - 1.6);
  const tail = polar(angle + Math.PI, 2.2);
  return { line: onTop([tail, tip], KNOB_TOP, P), tip: at([...tip, KNOB_TOP]) };
}
