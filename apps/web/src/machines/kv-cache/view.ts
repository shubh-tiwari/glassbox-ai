/**
 * World layout of the KV cache machine (world units ≈ 1 px; x, y on the bench, z up).
 *
 *   back:  a card-catalogue cabinet, 8 × 8 drawers = 64 batch slots (spec range 1–64)
 *   front: one drawer pulled out onto the bench, holding one request's cache as a card stack
 *   right: the range knob that sets the drawer ruler's full scale
 */
import { boxCorners, fitProjection, iso, type Plan, type Point3 } from "../kit/iso-kit";

export const WIDTH = 640;
export const HEIGHT = 320;
export const AZIMUTH = 54;

/* Bench */
export const BASE: Plan = { x: -178, y: -106, w: 356, d: 170, r: 10 };
export const BASE_H = 10;
export const FOOT_H = 4;

/* Cabinet */
export const CAB: Plan = { x: -150, y: -98, w: 300, d: 32, r: 2 };
export const CAB_FACE = CAB.y + CAB.d; // front face plane, y = -66
export const PLINTH_H = 5;
export const CAB_TOP = 94;
export const CAP_H = 4;
export const COLS = 8;
export const ROWS = 8;
export const SLOTS = COLS * ROWS;
export const DRAWER_MARGIN_X = 9;
export const DRAWER_MARGIN_Z = 5;
export const COL_PITCH = (CAB.w - DRAWER_MARGIN_X * 2) / COLS;
export const ROW_PITCH = (CAB_TOP - PLINTH_H - DRAWER_MARGIN_Z * 2) / ROWS;
export const DRAWER_W = COL_PITCH - 2.6;
export const DRAWER_H = ROW_PITCH - 2.4;
export const DRAWER_PROUD = 1.4;

/** Bottom-left corner (x, z) of drawer slot `index`, filled bottom row first, left to right. */
export function slotOrigin(index: number): [number, number] {
  const col = index % COLS;
  const row = Math.floor(index / COLS);
  return [CAB.x + DRAWER_MARGIN_X + col * COL_PITCH + 1.3, PLINTH_H + DRAWER_MARGIN_Z + row * ROW_PITCH + 1.2];
}

/* Bench drawer (one request) */
export const RUNNER_H = 1.5;
export const FLOOR_Z = RUNNER_H;
export const FLOOR_TOP = FLOOR_Z + 3;
export const TRAY_X0 = -136;
export const TRAY_X1 = 120;
export const WALL = 3;
export const TRAY_HALF = 30;
export const SIDE_TOP = 18;
export const END_TOP = 26;
/** Inside face of the back wall: where the first card stands. */
export const STACK_X0 = TRAY_X0 + 4;
/** Drawer length that corresponds to the range knob's full scale. */
export const FULL_SCALE = 224;
export const FRONT_WALL_X = TRAY_X1 - 4;

/** The two card columns: K cards on the far side, V cards on the near side. */
export const K_LANE = { y0: -26, y1: -2.5 } as const;
export const V_LANE = { y0: 2.5, y1: 26 } as const;
export const CARD_TOP = FLOOR_TOP + 24;
export const TAB_H = 2.6;
export const CARD_T = 0.9;

export const FOLLOWER_T = 3.5;
export const FOLLOWER_TOP = FLOOR_TOP + 17;
export const ROD_Z = FLOOR_TOP + 1.6;
export const ROD_R = 1.2;

/* Range knob */
export const KNOB_C: [number, number] = [150, 34];
export const DIAL_R = 15;
export const DIAL_H = 3;
export const KNOB_R = 8;
export const KNOB_H = 7;
/** The 11 range detents sweep 270°, starting at −135° (kit angle: 0 toward −y, clockwise from above). */
export const DETENT_FROM = (-135 * Math.PI) / 180;
export const DETENT_SPAN = (270 * Math.PI) / 180;

export const P = fitProjection(
  [
    ...boxCorners(BASE, -BASE_H - FOOT_H, 0),
    ...boxCorners({ x: CAB.x - 3, y: CAB.y - 3, w: CAB.w + 6, d: CAB.d + 6, r: 0 }, 0, CAB_TOP + CAP_H),
  ],
  WIDTH,
  HEIGHT,
  { pad: 18, azimuth: AZIMUTH },
);

export const at = (point: Point3) => iso(point, P);
