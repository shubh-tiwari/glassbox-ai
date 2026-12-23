import type * as React from "react";

/** Which interview a question belongs to. */
export interface StageLink {
  readonly href: string;
  readonly label: string;
}

export type QKind = "concepts" | "systems" | "theory";

export const KIND_LABEL: Record<QKind, string> = { concepts: "Concepts", systems: "Systems", theory: "Theory" };
export const KIND_HINT: Record<QKind, string> = {
  concepts: "ML / AI engineer: how it works and why",
  systems: "Inference and ML systems: memory, latency, cost",
  theory: "Research / applied scientist: the maths",
};

/** A question you answer out loud. */
export interface Question {
  readonly id: string;
  readonly kind: QKind;
  readonly q: string;
  /** An answer you could give in about thirty seconds. */
  readonly a: string;
  readonly follow?: readonly string[];
}

/** A question with a number for an answer, checked against the tested formulas. */
export interface ComputeQuestion<C> {
  readonly id: string;
  readonly kind: QKind;
  /** Self-contained: states every number needed. */
  readonly q: (ctx: C) => string;
  readonly answer: (ctx: C) => number;
  readonly unit: string;
  /** Accepted relative error. Default 2%. */
  readonly tolerance?: number;
  readonly working: (ctx: C) => string;
}

export interface Fact {
  readonly label: string;
  readonly value: string;
}

export interface Stage<C> {
  readonly id: string;
  readonly name: string;
  /** One sentence: what this stage is for. */
  readonly role: string;
  /** The tensor (or quantity) at this stage, shown on the map. Keep it short. */
  readonly shape: (ctx: C) => string;
  readonly how: (ctx: C) => readonly string[];
  /** Numbers for the current settings, all calculated. */
  readonly facts: (ctx: C) => readonly Fact[];
  /** What current models do here, and what changed. */
  readonly now: string;
  readonly questions: readonly Question[];
  readonly compute?: readonly ComputeQuestion<C>[];
  readonly mini?: (ctx: C) => React.ReactNode;
  /** A deeper page on this stage, when one is built. */
  readonly link?: StageLink;
  /** A second page that goes deeper, if there is one. */
  readonly link2?: StageLink;
}

/* ── The diagram ───────────────────────────────────────────────────── */

export type Point = readonly [number, number];

export interface MapNode {
  readonly stage: string;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
  readonly title: string;
  /** One line: title and shape side by side. */
  readonly pill?: boolean;
}

export interface MapWire {
  readonly pts: readonly Point[];
  /** Arrowhead at the end (default), both ends, or none. */
  readonly arrow?: "end" | "both" | "none";
  readonly dashed?: boolean;
}

export interface MapLayout {
  readonly width: number;
  readonly height: number;
  readonly nodes: readonly MapNode[];
  readonly frames: readonly { x: number; y: number; w: number; h: number; label: string; dashed?: boolean }[];
  readonly wires: readonly MapWire[];
  /** ⊕ where a branch adds back into the main path. */
  readonly joins: readonly Point[];
  readonly labels: readonly { x: number; y: number; text: string; anchor?: "start" | "middle" | "end" }[];
}

/** One stretch of the trip the data makes across the map. */
export interface JourneyLeg<C> {
  readonly seconds: number;
  readonly path: readonly Point[];
  /** Other things that move at the same time, such as the copy that skips a layer. */
  readonly also?: readonly (readonly Point[])[];
  /** What the travelling label reads; `f` is the share of this leg that is done. */
  readonly chip: (ctx: C, f: number) => string;
  readonly say: (ctx: C) => string;
}

export interface Track<C> {
  readonly id: "text" | "image";
  readonly name: string;
  readonly stages: readonly Stage<C>[];
  readonly layout: MapLayout;
  readonly journey: readonly JourneyLeg<C>[];
}
