import { gaussian, seededRandom } from "../random.js";

/**
 * An agent fills in an expense form by looking at the screen and clicking.
 *
 * The app is a real little state machine: a click does whatever lies under it at that moment, pages take time to load,
 * a banner pushes the form down, and a pop-up may cover it. The agent only knows what its last look showed.
 */

export const SCREEN = { width: 1280, height: 720 } as const;
export type Sees = "picture" | "list" | "both";
export type LookWhen = "new" | "always";
export type Waits = "no" | "fixed" | "still";
export interface ComputerDesign {
  readonly sees: Sees;
  /** Width of the picture it gets, in pixels. */
  readonly width: number;
  readonly look: LookWhen;
  readonly wait: Waits;
  /** Look again, closely, before it clicks something small. */
  readonly zoom: boolean;
  /** Let a person check the form before it is sent. */
  readonly ask: boolean;
}
export interface ComputerWorld {
  /** The longest time a page takes to load, in seconds. */
  readonly slow: number;
  /** The chance that a pop-up opens. */
  readonly popup: number;
}

/** What is assumed about the model. */
export const MODEL = { aim: 4, think: 1.5, perThousand: 0.5, answer: 150, click: 0.3, type: 0.6, person: 20 } as const;
export const ELEMENT_TOKENS = 40;
export const PICTURE_WIDTHS = [480, 800, 1280] as const;
export const ZOOM = 4;
/** Below this many pixels, a target counts as small. */
export const SMALL = 36;
export const FIXED_WAIT = 2;
export const QUIET = 0.5;
export const TEXT_HEIGHT = 14;
export const screenTokens = (width: number) => Math.round((width * ((width * SCREEN.height) / SCREEN.width)) / 750);
/** How far a click lands from where it should, in pixels of the screen (standard deviation in each direction). */
export const aimError = (width: number) => (MODEL.aim * SCREEN.width) / width;
/** The chance that a click aimed at the middle of a box lands inside it. */
export function hitChance(w: number, h: number, error: number): number {
  const inside = (half: number) => erf(half / error / Math.SQRT2);
  return error === 0 ? 1 : inside(w / 2) * inside(h / 2);
}
/** Error function, by its series. Good to 10 digits up to 4, and 1 after that. */
function erf(x: number): number {
  if (x > 4) return 1;
  let term = x;
  let sum = x;
  for (let n = 1; n < 80; n++) sum += (term *= (-x * x) / n) / (2 * n + 1);
  return (2 / Math.sqrt(Math.PI)) * sum;
}
/** The chance to notice that a value is wrong. It depends on how tall the letters are in the picture. */
export const readsChance = (width: number) => Math.max(0, Math.min(1, ((TEXT_HEIGHT * width) / SCREEN.width - 3) / 6));

export interface Box {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
  /** Drawn without a name: missing from the list of elements. */
  readonly drawn?: boolean;
}
export const CATEGORIES = ["Meals", "Travel", "Hotel", "Office", "Other"] as const;
export const WANTED = { amount: "48.50", category: "Travel", day: 14, ticked: true } as const;
export interface FormValues {
  readonly amount: string;
  readonly category: string;
  readonly day: number;
  readonly ticked: boolean;
}
const EMPTY: FormValues = { amount: "", category: "", day: 0, ticked: false };
export type Field = keyof FormValues;
export const FIELDS = ["amount", "category", "day", "ticked"] as const;

export interface ScreenState {
  readonly page: "list" | "loading" | "form" | "sent";
  readonly values: FormValues;
  readonly open: "category" | "day" | null;
  readonly focus: boolean;
  readonly banner: boolean;
  readonly popup: boolean;
}

/** Things that can be clicked. What comes later lies on top. */
export function boxesOf(s: ScreenState): Box[] {
  if (s.page === "loading" || s.page === "sent") return [];
  const boxes: Box[] = [];
  if (s.page === "list") boxes.push({ id: "export", x: 890, y: 100, w: 140, h: 44 }, { id: "new", x: 1050, y: 100, w: 170, h: 44 });
  else {
    const y = s.banner ? BANNER : 0;
    boxes.push(
      { id: "amount", x: 340, y: 210 + y, w: 260, h: 40 },
      { id: "day", x: 700, y: 210 + y, w: 260, h: 40 },
      { id: "category", x: 340, y: 310 + y, w: 260, h: 40 },
      { id: "ticked", x: 340, y: 520 + y, w: 16, h: 16 },
      { id: "discard", x: 340, y: 590 + y, w: 120, h: 40 },
      { id: "send", x: 480, y: 590 + y, w: 120, h: 40 },
    );
    if (s.open === "category") CATEGORIES.forEach((c, i) => boxes.push({ id: `category ${c}`, x: 340, y: 354 + i * 28 + y, w: 260, h: 28 }));
    if (s.open === "day") for (let d = 1; d <= 31; d++) boxes.push({ id: `day ${d}`, x: 700 + ((d + 1) % 7) * 37, y: 280 + Math.floor((d + 1) / 7) * 26 + y, w: 37, h: 26, drawn: true });
  }
  if (s.popup) boxes.push({ id: "popup", ...POPUP }, { id: "close", x: POPUP.x + POPUP.w - 30, y: POPUP.y + 14, w: 16, h: 16 });
  return boxes;
}
export const BANNER = 36;
export const POPUP = { x: 440, y: 190, w: 420, h: 370 } as const;
/** The rest of the page that a list also names: menu, headings, labels. */
const OTHER_ELEMENTS = 16;

export type ComputerStep =
  | { readonly kind: "look"; readonly from: number; readonly to: number; readonly tokens: number; readonly saw: ScreenState }
  | { readonly kind: "wait"; readonly from: number; readonly to: number }
  | { readonly kind: "zoom"; readonly from: number; readonly to: number; readonly tokens: number; readonly target: string }
  | { readonly kind: "click"; readonly from: number; readonly to: number; readonly target: string; readonly x: number; readonly y: number; readonly hit: string | null }
  | { readonly kind: "type"; readonly from: number; readonly to: number; readonly lost: boolean }
  | { readonly kind: "ask"; readonly from: number; readonly to: number; readonly wrong: readonly Field[] };
export type Outcome = "right" | "wrong" | "stuck";
export interface ComputerRun {
  readonly steps: readonly ComputerStep[];
  /** What the screen showed, from which second on. */
  readonly screens: readonly { readonly at: number; readonly state: ScreenState }[];
  readonly outcome: Outcome;
  readonly seconds: number;
  readonly tokens: number;
  readonly values: FormValues;
}
export const wrongFields = (v: FormValues): Field[] => FIELDS.filter((f) => v[f] !== WANTED[f]);

const MOST_STEPS = 60;
const MOST_SECONDS = 180;

export function runComputer(design: ComputerDesign, world: ComputerWorld, seed: number): ComputerRun {
  const random = seededRandom(seed * 7919 + 11);
  // What happens in the app is decided first, so that every agent meets the same app.
  const loads = Array.from({ length: 40 }, () => 0.2 + random() * Math.max(0, world.slow - 0.2));
  const menus = Array.from({ length: 80 }, () => (0.1 + random() * 0.5) * Math.min(1, world.slow));
  const bannerAfter = random() < 0.5 ? 0.1 + random() * 1.5 : Infinity;
  const popupAt = random() < world.popup ? 4 + random() * 16 : Infinity;

  let t = 0;
  let state: ScreenState = { page: "list", values: EMPTY, open: null, focus: false, banner: false, popup: false };
  const screens = [{ at: 0, state }];
  let pending: { at: number; change: (s: ScreenState) => ScreenState }[] = [];
  if (popupAt < Infinity) pending.push({ at: popupAt, change: (s) => ({ ...s, popup: true }) });
  const show = (at: number, next: ScreenState) => {
    state = next;
    screens.push({ at, state });
  };
  /** Let time pass in the app. */
  const until = (to: number) => {
    for (;;) {
      const next = pending.filter((p) => p.at <= to).sort((a, b) => a.at - b.at)[0];
      if (!next) break;
      pending = pending.filter((p) => p !== next);
      if (state.page !== "sent") show(next.at, next.change(state));
    }
    t = to;
  };

  const clickApp = (x: number, y: number): string | null => {
    const box = [...boxesOf(state)].reverse().find((b) => x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h);
    const id = box?.id ?? null;
    if (id === "popup" || state.page === "loading") return id;
    if (id === "close") {
      show(t, { ...state, popup: false });
      return id;
    }
    const s = { ...state, focus: false };
    if (id === "new") {
      show(t, { ...s, page: "loading", values: EMPTY, open: null, banner: false });
      const ready = t + loads.pop()!;
      pending.push({ at: ready, change: (v) => ({ ...v, page: "form" }) });
      if (bannerAfter < Infinity) pending.push({ at: ready + bannerAfter, change: (v) => (v.page === "form" ? { ...v, banner: true } : v) });
    } else if (id === "discard" && !s.open) show(t, { ...s, page: "list", values: EMPTY, open: null, banner: false });
    else if (id === "send" && !s.open) show(t, { ...s, page: "sent" });
    else if (id?.startsWith("category ")) show(t, { ...s, open: null, values: { ...s.values, category: id.slice(9) } });
    else if (id?.startsWith("day ")) show(t, { ...s, open: null, values: { ...s.values, day: Number(id.slice(4)) } });
    else if (id === "category" || id === "day") {
      if (s.open !== id) {
        show(t, { ...s, open: null });
        pending.push({ at: t + menus.pop()!, change: (v) => (v.page === "form" ? { ...v, open: id } : v) });
      }
    } else if (s.open) show(t, { ...s, open: null }); // a click beside an open menu only closes it
    else if (id === "amount") show(t, { ...s, focus: true });
    else if (id === "ticked") show(t, { ...s, values: { ...s.values, ticked: !s.values.ticked } });
    else show(t, s);
    return id;
  };

  const sent = () => state.page === "sent";

  /* ── the agent ── */

  const steps: ComputerStep[] = [];
  let tokens = 0;
  const picture = design.sees !== "list";
  const list = design.sees !== "picture";
  const missed = new Map<string, boolean>();
  let told = false;
  let view: ScreenState | null = null;
  let looks = 0;

  const look = () => {
    const saw = state;
    const cost = MODEL.answer + (picture ? screenTokens(design.width) : 0) + (list ? ELEMENT_TOKENS * (OTHER_ELEMENTS + boxesOf(saw).filter((b) => !b.drawn).length) : 0);
    const from = t;
    until(t + MODEL.think + (cost / 1000) * MODEL.perThousand);
    tokens += cost;
    steps.push({ kind: "look", from, to: t, tokens: cost, saw });
    // A wrong value in small print may look right. The same picture gives the same mistake again.
    const values: Record<string, unknown> = { ...saw.values };
    if (!list && !told)
      for (const f of FIELDS)
        if (saw.values[f] !== WANTED[f] && saw.values[f] !== EMPTY[f]) {
          const key = `${f} ${saw.values[f]}`;
          if (!missed.has(key)) missed.set(key, random() >= readsChance(design.width));
          if (missed.get(key)) values[f] = WANTED[f];
        }
    view = { ...saw, values: values as unknown as FormValues };
    looks++;
  };
  const pause = () => {
    const from = t;
    if (design.wait === "fixed") until(t + FIXED_WAIT);
    if (design.wait === "still") {
      let quiet = t;
      while (t - quiet < QUIET - 1e-9) {
        const before = screens.length;
        until(t + 0.1);
        if (screens.length > before || state.page === "loading") quiet = t;
      }
    }
    if (t > from) steps.push({ kind: "wait", from, to: t });
  };

  while (!sent() && steps.length < MOST_STEPS && t < MOST_SECONDS) {
    if (!view || design.look === "always") look();
    const v: ScreenState = view!;
    if (v.page === "loading") {
      if (design.look === "new") look();
      continue;
    }
    // An open menu comes first, since a click beside it would only close it.
    const wrong = v.open && v.values[v.open] !== WANTED[v.open] ? v.open : wrongFields(v.values)[0];
    const closes = v.open !== null && wrong !== v.open && !v.popup;
    let target: string;
    if (v.popup) target = "close";
    else if (v.page === "list") target = "new";
    else if (wrong === undefined) target = "send";
    else if (wrong === "amount" && v.focus) {
      const from = t;
      until(t + MODEL.type);
      const lost = !state.focus || state.popup;
      if (!lost) show(t, { ...state, values: { ...state.values, amount: WANTED.amount } });
      steps.push({ kind: "type", from, to: t, lost });
      view = { ...v, values: { ...v.values, amount: WANTED.amount } };
      looks = 0;
      continue;
    } else if ((wrong === "category" || wrong === "day") && v.open === wrong) target = `${wrong} ${WANTED[wrong]}`;
    else target = wrong;

    if (target === "send" && design.ask && !told) {
      const from = t;
      until(t + MODEL.person);
      told = true;
      steps.push({ kind: "ask", from, to: t, wrong: wrongFields(state.values) });
      if (state.page === "form" && wrongFields(state.values).length) view = null;
      if (!view) continue;
    }

    let box = boxesOf(v).find((b) => b.id === target);
    if (!box || (!picture && box.drawn)) {
      if (looks > 3) break; // it cannot find what it needs
      look();
      continue;
    }
    looks = 0;
    let off = 0;
    if (!list || box.drawn) {
      off = aimError(design.width);
      if (design.zoom && Math.min(box.w, box.h) < SMALL) {
        const from = t;
        box = boxesOf(state).find((b) => b.id === target) ?? box;
        const cost = MODEL.answer + screenTokens(design.width);
        until(t + MODEL.think + (cost / 1000) * MODEL.perThousand);
        tokens += cost;
        steps.push({ kind: "zoom", from, to: t, tokens: cost, target });
        off /= ZOOM;
      }
    }
    const x = box.x + box.w / 2 + off * gaussian(random);
    const y = box.y + box.h / 2 + off * gaussian(random);
    const from = t;
    until(t + MODEL.click);
    const hit = clickApp(x, y);
    steps.push({ kind: "click", from, to: t, target, x, y, hit });

    // It takes for granted that the click worked, until it looks again.
    if (target === "new") view = null;
    else if (closes) view = { ...v, open: null };
    else if (target === "close") view = { ...v, popup: false };
    else if (target === "amount") view = { ...v, focus: true, open: null };
    else if (target === "ticked") view = { ...v, focus: false, values: { ...v.values, ticked: true } };
    else if (target === "category" || target === "day") view = null;
    else if (target.startsWith("category ")) view = { ...v, open: null, values: { ...v.values, category: WANTED.category } };
    else if (target.startsWith("day ")) view = { ...v, open: null, values: { ...v.values, day: WANTED.day } };
    if (target !== "send" || !sent()) pause();
    if (target === "send") view = null;
  }
  return { steps, screens, outcome: !sent() ? "stuck" : wrongFields(state.values).length ? "wrong" : "right", seconds: t, tokens, values: state.values };
}

export interface ComputerTally {
  readonly right: number;
  readonly wrong: number;
  readonly stuck: number;
  /** Share of the forms that were sent with a mistake in this field. */
  readonly fields: Readonly<Record<Field, number>>;
  readonly seconds: number;
  readonly tokens: number;
}
export const FORMS = 300;
export function tallyComputer(design: ComputerDesign, world: ComputerWorld, forms = FORMS, seed = 1000): ComputerTally {
  const fields = { amount: 0, category: 0, day: 0, ticked: 0 };
  const sum = { right: 0, wrong: 0, stuck: 0, seconds: 0, tokens: 0 };
  for (let i = 0; i < forms; i++) {
    const run = runComputer(design, world, seed + i);
    sum[run.outcome]++;
    if (run.outcome === "wrong") for (const f of wrongFields(run.values)) fields[f] += 1 / forms;
    sum.seconds += run.seconds;
    sum.tokens += run.tokens;
  }
  return { right: sum.right / forms, wrong: sum.wrong / forms, stuck: sum.stuck / forms, fields, seconds: sum.seconds / forms, tokens: sum.tokens / forms };
}
