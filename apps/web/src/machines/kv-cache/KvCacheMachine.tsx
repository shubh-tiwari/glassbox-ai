import * as React from "react";
import type { KvCacheConfig } from "@glassbox/shared-types";
import { formatBytes } from "@glassbox/inference-core";
import { Dots, IsoFigure, Line, Plate, Solid } from "../kit/react/draw";
import { asksForStillness, follow, useInView, useLoop, useReadout } from "../kit/react/live";
import { slabOf, type SolidPaths } from "../kit/iso-kit";
import { BENCH, CABINET, DRAWERS, KNOB, OPENING, TRAY, detentAngle, pointerAt } from "./geometry";
import { FOLLOWER, atEnd, cardMarks, frontCards, stackBlocks, stackEnd } from "./frame";
import { CONCEPT_OF, fillAt, machineSpec, manualFill, readoutOf, requestBytes, timeAtFill, tipOf, type Concept, type Fill, type PartId } from "./model";
import { CARD_TOP, FOLLOWER_T, FRONT_WALL_X, FULL_SCALE, HEIGHT, P, ROD_R, ROD_Z, STACK_X0, WIDTH, at } from "./view";
import "./kv-cache.css";

/* ── Solids rewritten by the loop ───────────────────────────────────── */

interface SolidNodes {
  root: SVGGElement | null;
  fill: SVGPathElement | null;
  shades: (SVGPathElement | null)[];
  top: SVGPathElement | null;
  crease: SVGPathElement | null;
  edge: SVGPathElement | null;
}

const emptySolid = (): SolidNodes => ({ root: null, fill: null, shades: [null, null, null, null], top: null, crease: null, edge: null });

function writeSolid(nodes: SolidNodes, paths: SolidPaths | null) {
  if (!nodes.root) return;
  if (!paths) {
    nodes.root.style.display = "none";
    return;
  }
  nodes.root.style.display = "";
  nodes.fill?.setAttribute("d", paths.fill);
  paths.shades.forEach((d, i) => nodes.shades[i]?.setAttribute("d", d));
  nodes.top?.setAttribute("d", paths.top);
  nodes.crease?.setAttribute("d", paths.crease);
  nodes.edge?.setAttribute("d", paths.outline);
}

/** A solid whose paths are written by the loop; React renders it once, empty. */
function LiveSolid({ nodes, tone = "hi", part }: { nodes: SolidNodes; tone?: "hi" | "mid" | "lo"; part?: PartId }) {
  return (
    <g className="iso-solid" data-part={part} ref={(el) => void (nodes.root = el)} style={{ display: "none" }}>
      <path className="iso-fill" ref={(el) => void (nodes.fill = el)} />
      {[0, 1, 2, 3].map((i) => (
        <path key={i} className="iso-shade" data-shade={i} ref={(el) => void (nodes.shades[i] = el)} />
      ))}
      <path className="iso-top" ref={(el) => void (nodes.top = el)} />
      <path className="iso-line iso-crease" data-tone="faint" ref={(el) => void (nodes.crease = el)} />
      <path className="iso-line iso-edge" data-tone={tone} ref={(el) => void (nodes.edge = el)} />
    </g>
  );
}

/** The stretch of rod between the follower and the drawer front. */
const frontRod = (end: number) => {
  const from = end + FOLLOWER_T + 2.6;
  const length = FRONT_WALL_X - from;
  return length > 0.3 ? slabOf({ x: from, y: -ROD_R, w: length, d: ROD_R * 2, r: ROD_R - 0.1 }, ROD_Z - ROD_R, ROD_R * 2, P, 3) : null;
};

const RAIL_A = at([STACK_X0, 0, CARD_TOP]);
const RAIL_B = at([STACK_X0 + FULL_SCALE, 0, CARD_TOP]);

/** Share of full scale under a viewBox point, by projecting it onto the drawer's axis. */
function shareAt(px: number, py: number) {
  const [ax, ay] = RAIL_A;
  const dx = RAIL_B[0] - ax;
  const dy = RAIL_B[1] - ay;
  return Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
}

/* ── Component ──────────────────────────────────────────────────────── */

/** Commands for callers that drive the machine (the lesson's "try it" buttons). */
export interface KvCacheMachineHandle {
  /** Run the scripted request, from an empty drawer or from the current fill. */
  play(fromEmpty?: boolean): void;
  /** Stop and show exactly this many cached tokens. */
  hold(tokens: number): void;
  /** Stop and add (or remove) tokens relative to what is shown. */
  step(tokens: number): void;
}

export interface KvCacheMachineProps {
  readonly config: KvCacheConfig;
  readonly promptTokens: number;
  /** Formula term to highlight in the figure. */
  readonly focus?: Concept | null;
  /** The reader pointed at a part that stands for this term (or left it). */
  readonly onFocus?: (concept: Concept | null) => void;
  /** The reader clicked a cabinet drawer. */
  readonly onBatch?: (batchSize: number) => void;
  /** The reader clicked the card tabs. */
  readonly onCycleAttention?: () => void;
  readonly ref?: React.Ref<KvCacheMachineHandle>;
}

export function KvCacheMachine({ config, promptTokens, focus = null, onFocus, onBatch, onCycleAttention, ref }: KvCacheMachineProps) {
  const spec = React.useMemo(() => machineSpec(config), [config]);
  const cards = React.useMemo(() => frontCards(config.numKvHeads, spec.metadataShare), [config.numKvHeads, spec.metadataShare]);

  const { anchor, say } = useReadout<HTMLDivElement>();
  const visible = useInView(anchor);
  const svgRef = React.useRef<SVGSVGElement | null>(null);
  const sliderRef = React.useRef<HTMLInputElement | null>(null);
  const tipRef = React.useRef<HTMLDivElement | null>(null);

  const blocks = React.useRef([emptySolid(), emptySolid()]);
  const rod = React.useRef(emptySolid());
  const marks = React.useRef<SVGPathElement | null>(null);
  const moving = React.useRef<(SVGGElement | null)[]>([]);
  const dragging = React.useRef(false);
  const pointer = React.useRef<{ line: SVGPathElement | null; tip: SVGCircleElement | null }>({ line: null, tip: null });

  // Reduced motion: no scripted tour. The drawer starts with the prompt filed and the reader drives it.
  const [playing, setPlaying] = React.useState(() => !asksForStillness());
  const [tip, setTip] = React.useState<{ part: PartId; index: number } | null>(null);
  const state = React.useRef({
    clock: 0,
    manual: (asksForStillness() ? promptTokens : null) as number | null,
    end: STACK_X0,
    knob: detentAngle(spec.rangeIndex),
    shown: { filed: 0, phase: "empty" } as Fill,
  });
  const live = React.useRef({ spec, promptTokens, playing });
  live.current = { spec, promptTokens, playing };

  const kick = useLoop((dt, calm) => {
    const s = state.current;
    const { spec: sp, promptTokens: prompt, playing: on } = live.current;
    const S = sp.estimate.config.contextLength;
    if (s.manual === null && on) s.clock += dt;
    const fill = s.manual !== null ? manualFill(s.manual, prompt, S) : fillAt(s.clock, prompt, S);
    s.shown = fill;

    const target = stackEnd(sp, requestBytes(sp, fill.filed));
    // Freeing the cache empties the drawer at once; filing eases like a real follower.
    s.end = fill.filed === 0 ? target : follow(s.end, target, dt, 0.09, calm);
    s.knob = follow(s.knob, detentAngle(sp.rangeIndex), dt, 0.22, calm);

    const shown = stackBlocks(s.end);
    blocks.current.forEach((nodes, i) => writeSolid(nodes, shown ? shown[i]! : null));
    marks.current?.setAttribute("d", cardMarks(sp, s.end));
    writeSolid(rod.current, frontRod(s.end));
    const offset = atEnd(s.end);
    for (const node of moving.current) node?.setAttribute("transform", offset);
    const newest = moving.current[0];
    if (newest) newest.style.display = s.end - STACK_X0 > 0.05 ? "" : "none";
    const p = pointerAt(s.knob);
    pointer.current.line?.setAttribute("d", p.line);
    pointer.current.tip?.setAttribute("cx", `${p.tip[0]}`);
    pointer.current.tip?.setAttribute("cy", `${p.tip[1]}`);

    say(readoutOf(sp, fill));
    if (sliderRef.current && Number(sliderRef.current.value) !== fill.filed) sliderRef.current.value = `${fill.filed}`;

    const settled = Math.abs(s.end - target) < 1e-3 && Math.abs(s.knob - detentAngle(sp.rangeIndex)) < 1e-4;
    return on || !settled;
  }, visible);

  React.useEffect(() => {
    kick();
  }, [spec, cards, playing, kick]);

  /** Stop the script and show exactly `tokens`. It stays there until the reader plays again. */
  const hold = React.useCallback(
    (tokens: number) => {
      // Not clamped to the context here: "as many as fit" must keep meaning that when the context changes.
      state.current.manual = Math.max(0, Math.round(tokens));
      setPlaying(false);
      kick();
    },
    [kick],
  );

  const play = React.useCallback(
    (fromEmpty = false) => {
      const s = state.current;
      const { spec: sp, promptTokens: prompt } = live.current;
      const S = sp.estimate.config.contextLength;
      // Restart when asked to, or when the drawer is already full and there is nothing left to watch.
      s.clock = fromEmpty || s.shown.filed >= S ? 0 : timeAtFill(s.shown.filed, prompt, S);
      s.manual = null;
      setPlaying(true);
      kick();
    },
    [kick],
  );

  const pause = () => {
    // Freeze on the token count that is showing right now.
    state.current.manual = state.current.shown.filed;
    setPlaying(false);
  };

  React.useImperativeHandle(ref, () => ({ play, hold, step: (tokens) => hold(state.current.shown.filed + tokens) }), [play, hold]);

  /* Pointer: one delegated handler reads which part is under it. */
  const partUnder = (target: EventTarget) => {
    const el = target instanceof Element ? target.closest<SVGElement>("[data-part]") : null;
    const inTray = target instanceof Element && target.closest('[data-zone="tray"]') !== null;
    return { part: (el?.dataset.part as PartId | undefined) ?? null, index: Number(el?.dataset.index ?? 0), inTray };
  };

  /** File as many tokens as reach the pointer's position along the drawer. */
  const scrubTo = (event: React.PointerEvent) => {
    const matrix = svgRef.current?.getScreenCTM();
    if (!matrix) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    hold((shareAt(point.x, point.y) * spec.rangeBytes) / spec.estimate.bytesPerToken);
  };

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    const { part, inTray } = partUnder(event.target);
    // The newest cards are a button (next attention type), not a handle.
    if (!inTray || part === "cards" || part === "tabs") return;
    dragging.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    scrubTo(event);
  };

  const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging.current) return;
    dragging.current = false;
    event.currentTarget.releasePointerCapture(event.pointerId);
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (dragging.current) {
      scrubTo(event);
      return;
    }
    const { part, index } = partUnder(event.target);
    if (part !== (tip?.part ?? null) || index !== (tip?.index ?? 0)) {
      setTip(part ? { part, index } : null);
      onFocus?.(part ? CONCEPT_OF[part] : null);
    }
    const box = tipRef.current;
    if (box && part) {
      const frame = event.currentTarget.getBoundingClientRect();
      const x = event.clientX - frame.left;
      const y = event.clientY - frame.top;
      const left = x > frame.width - 250 ? x - 236 : x + 16;
      box.style.transform = `translate(${Math.round(left)}px, ${Math.round(y + 18)}px)`;
    }
  };

  const onPointerLeave = () => {
    setTip(null);
    onFocus?.(null);
  };

  const onClick = (event: React.MouseEvent) => {
    const { part, index } = partUnder(event.target);
    if (part === "drawer") onBatch?.(index + 1);
    else if (part === "opening") onBatch?.(1);
    else if (part === "cards" || part === "tabs") onCycleAttention?.();
  };

  const onKey = (event: React.KeyboardEvent) => {
    const S = config.contextLength;
    const now = state.current.shown.filed;
    const step = spec.tokensPerMark * (event.shiftKey ? 8 : 1);
    const moves: Record<string, number> = { ArrowRight: now + step, ArrowUp: now + step, ArrowLeft: now - step, ArrowDown: now - step, Home: 0, End: S };
    if (event.key in moves) {
      event.preventDefault();
      hold(moves[event.key]!);
    } else if (event.key === " ") {
      event.preventDefault();
      if (playing) pause();
      else play();
    }
  };

  const used = config.batchSize;
  const range = formatBytes(spec.rangeBytes, 0);
  const perToken = formatBytes(spec.estimate.bytesPerToken);
  const shownTip = tip ? tipOf(tip.part, spec, tip.index) : null;
  const mark = spec.tokensPerMark;

  return (
    <Plate
      fig="Fig 1"
      title="KV cache drawer"
      hint="Drag · click · point"
      readout={readoutOf(spec, { filed: 0, phase: "empty" })}
      keys={[
        { mark: "lit", label: `Newest token's K and V cards, one tab per KV head (${config.numKvHeads})` },
        { mark: "flat", label: `Ruler full scale ${range} (knob)` },
        { mark: "dim", label: `A card edge every ${mark.toLocaleString("en-US")} tokens` },
        ...(spec.metadataShare > 0 ? [{ mark: "raised" as const, label: `Shaded band: scale / zero-point metadata, ${(spec.metadataShare * 100).toFixed(1)}% of each card` }] : []),
      ]}
      caption={`One request's KV cache as a drawer of cards. Every token files one K card and one V card holding all ${config.numLayers} layers × ${config.numKvHeads} KV heads × ${config.headDim} dims at ${config.precision}: ${perToken} per token. The cabinet behind holds one drawer per request in the batch: ${used} of 64 in use. Calculated from the KV formula, not measured on a GPU.`}
    >
      <div
        ref={anchor}
        className="kv-stage"
        data-focus={focus ?? undefined}
        tabIndex={0}
        role="slider"
        aria-label="KV cache drawer. Arrow keys file or remove tokens, Home empties, End fills to the context length, Space plays or pauses the scripted request."
        aria-valuemin={0}
        aria-valuemax={config.contextLength}
        aria-valuenow={state.current.shown.filed}
        aria-valuetext={`${config.contextLength.toLocaleString("en-US")} token context, ${formatBytes(spec.estimate.bytesPerRequest)} per full request, batch ${used}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onPointerLeave={onPointerLeave}
        onClick={onClick}
        onKeyDown={onKey}
      >
        <IsoFigure width={WIDTH} height={HEIGHT} label={`A card-catalogue cabinet of 64 drawers, one per request in the batch, ${used} in use. One drawer stands open on the bench, holding a stack of K and V cards that grows as tokens are cached, read against a ruler whose full scale is set by a range knob.`}>
          <g ref={(el) => void (svgRef.current = el?.ownerSVGElement ?? null)} />
          {BENCH_ART}
          {CABINET_ART}
          <Drawers used={used} />
          <g data-zone="tray">
            {TRAY_BACK}
            <LiveSolid nodes={blocks.current[0]!} tone="hi" part="stack" />
            <LiveSolid nodes={blocks.current[1]!} tone="hi" part="stack" />
            <path className="iso-line kv-marks" data-tone="lo" data-part="stack" ref={(el) => void (marks.current = el)} />
            <g ref={(el) => void (moving.current[0] = el)} style={{ display: "none" }}>
              <g data-part="cards">
                {cards.cards.map((paths, i) => (
                  <Solid key={i} paths={paths} tone="hi" lit />
                ))}
              </g>
              {cards.meta ? <path className="kv-meta" data-part="meta" d={cards.meta} /> : null}
              <g data-part="tabs">
                {cards.tabs.map((paths, i) => (
                  <Solid key={i} paths={paths} tone="hi" lit crease="none" />
                ))}
              </g>
            </g>
            <g data-part="follower" ref={(el) => void (moving.current[1] = el)}>
              <Solid paths={FOLLOWER.plate} tone="mid" />
              <Solid paths={FOLLOWER.collar} tone="mid" />
              <Solid paths={FOLLOWER.latch} tone="mid" />
              <Line d={FOLLOWER.latchGrip} tone="lo" />
              <Dots points={FOLLOWER.screws} size={0.45} tone="mid" />
            </g>
            <LiveSolid nodes={rod.current} tone="mid" />
            {TRAY_FRONT}
          </g>
          <g data-part="knob">
            {KNOB_ART}
            <path className="iso-line" data-tone="hi" ref={(el) => void (pointer.current.line = el)} />
            <circle className="kv-pointer-tip" r={0.7} ref={(el) => void (pointer.current.tip = el)} />
          </g>
        </IsoFigure>
        <div className="kv-tip" ref={tipRef} role="status" hidden={!shownTip}>
          {shownTip ? (
            <>
              <strong>{shownTip.title}</strong>
              <span>{shownTip.body}</span>
              {shownTip.action ? <em>{shownTip.action}</em> : null}
            </>
          ) : null}
        </div>
      </div>
      <div className="kv-transport">
        <div className="kv-steps" role="group" aria-label="Step the request">
          <button type="button" className="kv-button" onClick={() => hold(0)} title="Request finished: its cache is freed">
            Empty
          </button>
          <button type="button" className="kv-button" onClick={() => hold(promptTokens)} title="File every prompt token at once">
            Prefill
          </button>
          <button type="button" className="kv-button" onClick={() => hold(state.current.shown.filed + 1)} title="One decode step files one token">
            +1 token
          </button>
          <button type="button" className="kv-button" onClick={() => hold(state.current.shown.filed + mark)} title={`${mark.toLocaleString("en-US")} decode steps: one drawn card edge`}>
            +{mark.toLocaleString("en-US")}
          </button>
          <button type="button" className="kv-button" data-primary="" onClick={() => (playing ? pause() : play())}>
            {playing ? "Pause" : "Play"}
          </button>
        </div>
        <input
          ref={sliderRef}
          className="kv-slider"
          type="range"
          min={0}
          max={config.contextLength}
          step={1}
          defaultValue={0}
          aria-label="Tokens cached for this request"
          onInput={(e) => hold(Number((e.target as HTMLInputElement).value))}
        />
        <span className="kv-transport-note">
          full scale {range} · {perToken} per token · {config.contextLength.toLocaleString("en-US")} token context
        </span>
      </div>
    </Plate>
  );
}

/* ── Static art, built once ─────────────────────────────────────────── */

const BENCH_ART = (
  <g key="bench">
    <path className="iso-halo" d={BENCH.halo} />
    {BENCH.feet.map((parts, i) => (
      <g key={i}>
        {parts.map((paths, j) => (
          <Solid key={j} paths={paths} tone={j ? "mid" : "lo"} />
        ))}
      </g>
    ))}
    <Solid paths={BENCH.slab} tone="mid" />
    <Line d={BENCH.groove} tone="lo" />
    <Line d={BENCH.screwRings} tone="lo" />
    <Dots points={BENCH.screws} size={0.5} tone="mid" />
    <Solid paths={BENCH.label} tone="lo" crease="none" />
    <Line d={BENCH.labelLine} tone="faint" />
    <Line d={BENCH.labelRule} tone="lo" free />
    <Dots points={BENCH.labelScrews} size={0.45} tone="mid" />
  </g>
);

const CABINET_ART = (
  <g key="cabinet">
    <path className="iso-halo" d={CABINET.halo} />
    <Solid paths={CABINET.plinth} tone="lo" />
    <Solid paths={CABINET.body} tone="mid" inner={<Line d={CABINET.frame} tone="faint" />} />
    <Line d={CABINET.sidePanel} tone="faint" />
    <Dots points={CABINET.sideScrews} size={0.45} tone="mid" />
    <g data-part="opening">
      <path className="kv-void" d={OPENING.void} />
      <path className="kv-void-side" d={OPENING.side} />
      <path className="kv-void-floor" d={OPENING.floor} />
      <Line d={OPENING.rim} tone="lo" />
    </g>
    <Solid paths={CABINET.cap} tone="mid" />
    <Line d={CABINET.capSeam} tone="faint" />
  </g>
);

/** The 63 drawers still in the cabinet. Slot `index` is request `index + 1`. */
const Drawers = React.memo(function Drawers({ used }: { used: number }) {
  return (
    <g className="kv-drawers">
      {DRAWERS.map((d) => {
        const inUse = d.index < used;
        return (
          <g key={d.index} data-part="drawer" data-index={d.index} data-used={inUse ? "" : undefined}>
            <Solid paths={d.front} tone={inUse ? "hi" : "lo"} />
            <Line d={d.holder} tone={inUse ? "mid" : "faint"} />
            {inUse ? <path className="kv-label" d={d.card} /> : null}
            <Solid paths={d.pull} tone={inUse ? "mid" : "lo"} crease="none" />
          </g>
        );
      })}
    </g>
  );
});

const TRAY_BACK = (
  <g key="tray-back">
    <path className="iso-halo" d={TRAY.halo} />
    {TRAY.runners.map((paths, i) => (
      <Solid key={i} paths={paths} tone="lo" />
    ))}
    <Solid paths={TRAY.floor} tone="mid" />
    <Line d={TRAY.floorGroove} tone="faint" />
    <Solid paths={TRAY.back} tone="mid" />
    <Solid paths={TRAY.far} tone="mid" />
    <Solid paths={TRAY.rod} tone="mid" crease="none" />
  </g>
);

const TRAY_FRONT = (
  <g key="tray-front">
    <Solid paths={TRAY.near} tone="mid" />
    <g data-part="ruler">
      <Solid paths={TRAY.strip} tone="lo" crease="none" />
      <Line d={TRAY.ruleMinor} tone="lo" />
      <Line d={TRAY.ruleMajor} tone="mid" />
      <Line d={TRAY.zero} tone="hi" />
    </g>
    <Solid paths={TRAY.front} tone="mid" />
    <Line d={TRAY.frontHolder} tone="lo" />
    <path className="kv-label" d={TRAY.frontHolderCard} />
    <Line d={TRAY.rodNut} tone="lo" />
    <Dots points={[TRAY.rodNutDot]} size={0.55} tone="mid" />
    {TRAY.handlePosts.map((paths, i) => (
      <Solid key={i} paths={paths} tone="mid" />
    ))}
    <Solid paths={TRAY.handleBar} tone="mid" />
    <Dots points={TRAY.wallScrews} size={0.45} tone="mid" />
  </g>
);

const KNOB_ART = (
  <g key="knob">
    <path className="iso-halo" d={KNOB.halo} />
    <Solid paths={KNOB.dial} tone="lo" />
    <Line d={KNOB.dialRing} tone="faint" />
    <Dots points={KNOB.detents} size={0.55} tone="hi" />
    <Solid paths={KNOB.collar} tone="mid" />
    <Solid paths={KNOB.knob} tone="mid" inner={<Line d={KNOB.band} tone="faint" />} />
    <Line d={KNOB.knurl} tone="faint" />
    <Line d={KNOB.face} tone="lo" />
  </g>
);
