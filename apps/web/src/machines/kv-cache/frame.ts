/** Parts of the KV cache machine that depend on the configuration or on time. */
import { onTop, pathOf, slabOf, translateAlong, type SolidPaths } from "../kit/iso-kit";
import type { MachineSpec } from "./model";
import {
  CARD_T,
  CARD_TOP,
  FLOOR_TOP,
  FOLLOWER_T,
  FOLLOWER_TOP,
  FULL_SCALE,
  K_LANE,
  P,
  ROD_R,
  ROD_Z,
  STACK_X0,
  TAB_H,
  TRAY_HALF,
  V_LANE,
  WALL,
  at,
} from "./view";

type Lane = { readonly y0: number; readonly y1: number };
const LANES: readonly Lane[] = [K_LANE, V_LANE];

/** World x of the stack's front face when `bytes` are filed under the current range. */
export const stackEnd = (spec: MachineSpec, bytes: number) => STACK_X0 + (bytes / spec.rangeBytes) * FULL_SCALE;

/** The K and V card blocks from the back wall to `end`, or null when the drawer is empty. */
export function stackBlocks(end: number): SolidPaths[] | null {
  const length = end - STACK_X0;
  if (length < 0.05) return null;
  return LANES.map(({ y0, y1 }) => slabOf({ x: STACK_X0, y: y0, w: length, d: y1 - y0, r: 0 }, FLOOR_TOP, CARD_TOP - FLOOR_TOP, P, 2));
}

/**
 * Card edges every `tokensPerMark` tokens, up to the stack's front: across the top of both
 * lanes and down the near face of the V lane. Each line runs edge to edge of its face.
 */
export function cardMarks(spec: MachineSpec, end: number): string {
  const lines: string[] = [];
  const step = spec.tokensPerMark;
  const perToken = spec.estimate.bytesPerToken;
  for (let token = step; ; token += step) {
    const x = stackEnd(spec, token * perToken);
    if (x > end - 0.6) break;
    for (const { y0, y1 } of LANES) lines.push(onTop([[x, y0], [x, y1]], CARD_TOP, P));
    lines.push(pathOf([at([x, V_LANE.y1, CARD_TOP]), at([x, V_LANE.y1, FLOOR_TOP])]));
  }
  return lines.join("");
}

/** Screen offset that moves parts built at the back wall to the stack's front. */
export const atEnd = (end: number) => translateAlong(P, [end - STACK_X0, 0, 0]);

export interface FrontCards {
  /** One K card and one V card, each with a tab per KV head. */
  readonly cards: SolidPaths[];
  readonly tabs: SolidPaths[];
  /** Band on each card's face whose height is the metadata share of the card's bytes. */
  readonly meta: string;
}

/**
 * The newest token's cards, built standing at the back wall and moved with atEnd().
 * Tabs: one per KV head, so MHA reads as a comb, GQA as a few tabs and MQA as one.
 */
export function frontCards(kvHeads: number, metadataShare: number): FrontCards {
  const x0 = STACK_X0 - CARD_T;
  const cards = LANES.map(({ y0, y1 }) => slabOf({ x: x0, y: y0, w: CARD_T, d: y1 - y0, r: 0 }, FLOOR_TOP, CARD_TOP - FLOOR_TOP, P, 2));
  const tabs: SolidPaths[] = [];
  for (const { y0, y1 } of LANES) {
    const slot = (y1 - y0) / kvHeads;
    const width = kvHeads === 1 ? slot * 0.42 : slot * 0.64;
    for (let head = 0; head < kvHeads; head++) {
      const cy = y0 + slot * (head + 0.5);
      tabs.push(slabOf({ x: x0, y: cy - width / 2, w: CARD_T, d: width, r: 0 }, CARD_TOP, TAB_H, P, 2));
    }
  }
  const height = (CARD_TOP - FLOOR_TOP) * metadataShare;
  const meta =
    height < 0.05
      ? ""
      : LANES.map(({ y0, y1 }) =>
          pathOf([at([STACK_X0, y0, CARD_TOP - height]), at([STACK_X0, y1, CARD_TOP - height]), at([STACK_X0, y1, CARD_TOP]), at([STACK_X0, y0, CARD_TOP])], true),
        ).join("");
  return { cards, tabs, meta };
}

/** The follower: a plate on the rod that keeps the cards standing, with its latch and collar. */
const INNER = TRAY_HALF - WALL - 0.5;
export const FOLLOWER = {
  plate: slabOf({ x: STACK_X0, y: -INNER, w: FOLLOWER_T, d: INNER * 2, r: 0.8 }, FLOOR_TOP, FOLLOWER_TOP - FLOOR_TOP, P, 2, 0.4),
  latch: slabOf({ x: STACK_X0 + 0.4, y: -5, w: FOLLOWER_T + 3.6, d: 10, r: 1.2 }, FOLLOWER_TOP, 2.4, P, 3, 0.4),
  latchGrip: onTop([[STACK_X0 + FOLLOWER_T + 1.2, -3.4], [STACK_X0 + FOLLOWER_T + 1.2, 3.4]], FOLLOWER_TOP + 2.4, P),
  collar: slabOf({ x: STACK_X0 + FOLLOWER_T, y: -ROD_R - 1.4, w: 2.6, d: ROD_R * 2 + 2.8, r: 1 }, ROD_Z - ROD_R - 1.4, ROD_R * 2 + 2.8, P, 3),
  screws: [-INNER + 4, INNER - 4].map((y) => at([STACK_X0 + FOLLOWER_T, y, FOLLOWER_TOP - 3])),
};
