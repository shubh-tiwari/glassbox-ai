import * as React from "react";
import { PRECISIONS, type KvCacheConfig, type Precision, type QuantizationScheme } from "@glassbox/shared-types";
import {
  CONTROL_RANGES,
  MODEL_PRESETS,
  NOMINAL_BITS,
  attentionKind,
  defaultQuantization,
  estimateKvCache,
  formatBytes,
  isQuantized,
  validateKvCacheConfig,
  vectorStorage,
  type ModelPresetId,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { KvCacheMachine, type KvCacheMachineHandle } from "../machines/kv-cache/KvCacheMachine";
import type { Concept } from "../machines/kv-cache/model";
import { KvLesson } from "./KvLesson";
import { CodeFile } from "../components/CodeFile";
import { Markdown } from "../components/Markdown";
import { Tabs } from "../components/Tabs";
import { QuestionList } from "../study/Questions";
import { resolveCompute } from "../study/StageView";
import { go } from "../study/route";
import { TEXT_TRACK, defaultTextCtx } from "../study/text";
import { EXERCISES, useExerciseFiles } from "../practice-files";
import "../study/study.css";

/* ── State ───────────────────────────────────────────────────────────── */

type GroupChoice = "vector" | 32 | 64 | 128;

export interface LabState {
  preset: ModelPresetId | "custom";
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  batchSize: number;
  contextLength: number;
  promptTokens: number;
  precision: Precision;
  group: GroupChoice;
  scaleBytes: 2 | 4;
  zeroPointBytes: 0 | 1 | 2;
}

const CONTEXTS = Array.from({ length: 9 }, (_, i) => 128 * 2 ** i); // 128 … 32768

function fromPreset(id: ModelPresetId, keep?: LabState): LabState {
  const m = MODEL_PRESETS[id];
  const contextLength = Math.min(m.maxContextLength, CONTROL_RANGES.contextLength.max);
  return {
    preset: id,
    numLayers: m.numLayers,
    numHeads: m.numHeads,
    numKvHeads: m.numKvHeads,
    headDim: m.headDim,
    batchSize: keep?.batchSize ?? 8,
    contextLength,
    promptTokens: Math.round(contextLength / 4),
    precision: keep?.precision ?? "FP16",
    ...quantDefaults(keep?.precision ?? "FP16"),
  };
}

export function quantDefaults(p: Precision): Pick<LabState, "group" | "scaleBytes" | "zeroPointBytes"> {
  return p === "INT4" ? { group: 32, scaleBytes: 2, zeroPointBytes: 2 } : { group: "vector", scaleBytes: 2, zeroPointBytes: 0 };
}

const divisorsOf = (n: number) => Array.from({ length: n }, (_, i) => i + 1).filter((d) => n % d === 0 && d <= CONTROL_RANGES.numKvHeads.max);

function nearestDivisor(n: number, want: number) {
  return divisorsOf(n).reduce((best, d) => (Math.abs(d - want) < Math.abs(best - want) ? d : best), 1);
}

/** Largest divisor of numHeads between 2 and 8 that is not numHeads itself: a typical GQA group count. */
export function gqaHeadsFor(numHeads: number): number | null {
  const options = divisorsOf(numHeads).filter((d) => d >= 2 && d <= 8 && d < numHeads);
  return options.length ? options[options.length - 1]! : null;
}

function quantization(s: LabState): QuantizationScheme | undefined {
  if (!isQuantized(s.precision)) return undefined;
  return {
    bitsPerElement: NOMINAL_BITS[s.precision],
    groupSize: s.group === "vector" ? s.headDim : s.group,
    scaleBytes: s.scaleBytes,
    zeroPointBytes: s.zeroPointBytes,
  };
}

function configOf(s: LabState): KvCacheConfig {
  const q = quantization(s);
  return {
    numLayers: s.numLayers,
    numKvHeads: s.numKvHeads,
    headDim: s.headDim,
    batchSize: s.batchSize,
    contextLength: s.contextLength,
    precision: s.precision,
    ...(q ? { quantization: q } : {}),
  };
}

/* ── Page ────────────────────────────────────────────────────────────── */

const TABS = [
  { id: "visualize", label: "Visualize", href: "#/kv-cache" },
  { id: "learn", label: "Learn", href: "#/kv-cache/learn" },
  { id: "code", label: "Code", href: "#/kv-cache/code" },
  { id: "practice", label: "Practice", href: "#/kv-cache/practice" },
] as const;

const KV_STAGE = TEXT_TRACK.stages.find((stage) => stage.id === "kv")!;
const KV_COMPUTE = (KV_STAGE.compute ?? []).map((q) => resolveCompute(q, defaultTextCtx()));

export function KvCachePage({ tab: requested }: { tab: string | null }) {
  const tab = TABS.find((t) => t.id === requested)?.id ?? "visualize";
  const { files, failed } = useExerciseFiles(EXERCISES.kvCache, tab === "code" || tab === "practice");
  const [s, setS] = React.useState<LabState>(() => fromPreset("llama3-8b"));
  const set = (patch: Partial<LabState>) => setS((prev) => ({ ...prev, preset: "custom", ...patch }));

  const draft = React.useMemo(() => configOf(s), [s]);
  const check = validateKvCacheConfig(draft);
  // The machine only ever sees a configuration that passed validation.
  const lastGood = React.useRef(draft);
  if (check.ok) lastGood.current = draft;
  const config = lastGood.current;
  const estimate = estimateKvCache(config);

  const kind = attentionKind(s.numHeads, s.numKvHeads);
  const gqa = gqaHeadsFor(s.numHeads);

  const machine = React.useRef<KvCacheMachineHandle>(null);
  /** The formula term being pointed at, from the formula, the figure or the lesson. */
  const [pointed, setPointed] = React.useState<Concept | null>(null);
  /** The part the open lesson step is about: lit until the reader points at something else. */
  const [taught, setTaught] = React.useState<Concept | null>(null);
  const learning = tab === "learn";
  const focus = pointed ?? (learning ? taught : null);

  /** MHA → GQA → MQA → MHA, skipping kinds this head count cannot form. */
  const cycleAttention = () => {
    const order = [s.numHeads <= CONTROL_RANGES.numKvHeads.max ? s.numHeads : null, gqa, 1].filter((h): h is number => h !== null);
    const at = order.indexOf(s.numKvHeads);
    set({ numKvHeads: order[(at + 1) % order.length]! });
  };

  return (
    <div className="page">
      <header className="page-head">
        <h1>Every token you process leaves two vectors behind in every layer.</h1>
        <p className="lede">
          To generate the next token, attention needs the key and value of every earlier token. Inference engines keep them instead of recomputing them: that is the KV cache. It grows by one entry per
          token, per layer, per KV head, for every request in the batch, and it lives in GPU memory until the request finishes.
        </p>
      </header>
      <Tabs tabs={TABS} active={tab} label="KV cache: ways to study it" />

      {tab === "code" ? (
        <section className="tab-body" aria-label="Code">
          <div className="tab-intro">
            <h2>The same thing in about 70 lines of Python</h2>
            <p>
              Two parts. First the size formula this page draws, including the extra bytes quantized formats need. Then a working cache: one attention layer where <code>forward_full</code> recomputes
              every key and value, and <code>step</code> reads them from the cache. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
            </p>
          </div>
          {files ? <CodeFile path="practice/01-kv-cache/solution.py" text={files.solution} /> : null}
        </section>
      ) : null}

      {failed && !files && (tab === "code" || tab === "practice") ? <p className="note">The files could not be loaded. Check your connection and open this tab again.</p> : null}

      {tab === "practice" && files ? (
        <section className="tab-body" aria-label="Practice">
          <div className="practice-grid">
            <div className="panel">
              <Markdown text={files.readme} />
            </div>
            <div className="practice-files">
              <CodeFile path="practice/01-kv-cache/starter.py" text={files.starter} note="fill in the TODOs" />
              <details className="code-more">
                <summary>What the tests check: test_kv_cache.py</summary>
                <CodeFile path="practice/01-kv-cache/test_kv_cache.py" text={files.tests} />
              </details>
              <p className="note">
                The byte counts the tests expect are read from <code>expected.json</code>, and the site's own formulas are tested against that same file, so your Python should produce the numbers this
                page shows. First-time setup is in <code>practice/README.md</code>.
              </p>
            </div>
          </div>
          <div className="panel stage-interview">
            <h2>Questions on this topic</h2>
            <QuestionList questions={KV_STAGE.questions} compute={KV_COMPUTE} />
          </div>
        </section>
      ) : null}

      {tab === "visualize" || tab === "learn" ? (
      <>
      <div className="lab" data-learning={learning ? "" : undefined}>
        <aside className="panel controls" aria-label="KV cache configuration">
          <div className="ctl">
            <div className="ctl-head">
              <label htmlFor="preset">Model shape</label>
            </div>
            <select id="preset" value={s.preset} onChange={(e) => e.target.value !== "custom" && setS((prev) => fromPreset(e.target.value as ModelPresetId, prev))}>
              {Object.entries(MODEL_PRESETS).map(([id, m]) => (
                <option key={id} value={id}>
                  {m.name}
                </option>
              ))}
              <option value="custom" disabled>
                Custom
              </option>
            </select>
            <p className="ctl-hint">Architecture shape only. No weights are loaded.</p>
          </div>

          <Slider label="Layers · L" value={s.numLayers} {...CONTROL_RANGES.numLayers} onChange={(v) => set({ numLayers: v })} />
          <Slider
            label="Query heads"
            value={s.numHeads}
            {...CONTROL_RANGES.numHeads}
            onChange={(v) => set({ numHeads: v, numKvHeads: nearestDivisor(v, s.numKvHeads) })}
          />
          <Segmented
            label={`Attention · ${kind}`}
            value={kind}
            options={[
              { value: "MHA", label: "MHA", disabled: s.numHeads > CONTROL_RANGES.numKvHeads.max, title: "One KV head per query head" },
              { value: "GQA", label: gqa ? `GQA ${gqa}` : "GQA", disabled: gqa === null, title: gqa ? `${s.numHeads / gqa} query heads share each KV head` : `${s.numHeads} has no divisor between 2 and 8` },
              { value: "MQA", label: "MQA", title: "All query heads share one KV head" },
            ]}
            onChange={(k) => set({ numKvHeads: k === "MHA" ? s.numHeads : k === "MQA" ? 1 : gqa! })}
          />
          <Slider
            label="KV heads · H_kv"
            value={divisorsOf(s.numHeads).indexOf(s.numKvHeads)}
            min={0}
            max={divisorsOf(s.numHeads).length - 1}
            display={`${s.numKvHeads}`}
            hint={`Must divide ${s.numHeads} query heads.`}
            onChange={(i) => set({ numKvHeads: divisorsOf(s.numHeads)[i]! })}
          />
          <Slider label="Head dimension · D" value={s.headDim} {...CONTROL_RANGES.headDim} step={16} onChange={(v) => set({ headDim: v })} />
          <Slider label="Batch · B" value={s.batchSize} {...CONTROL_RANGES.batchSize} hint="Concurrent requests: drawers in use." onChange={(v) => set({ batchSize: v })} />
          <Slider
            label="Context · S"
            value={CONTEXTS.indexOf(s.contextLength)}
            min={0}
            max={CONTEXTS.length - 1}
            display={`${s.contextLength.toLocaleString("en-US")} tok`}
            onChange={(i) => {
              const contextLength = CONTEXTS[i]!;
              set({ contextLength, promptTokens: Math.min(s.promptTokens, contextLength) });
            }}
          />
          <Slider
            label="Prompt (prefill)"
            value={s.promptTokens}
            min={1}
            max={s.contextLength}
            display={`${s.promptTokens.toLocaleString("en-US")} tok`}
            hint="Filed at once in prefill; the rest arrive one per decode step."
            onChange={(v) => set({ promptTokens: v })}
          />
          <Segmented
            label="KV precision"
            value={s.precision}
            options={PRECISIONS.map((p) => ({ value: p, label: p }))}
            onChange={(p) => set({ precision: p, ...quantDefaults(p) })}
          />
          {isQuantized(s.precision) ? (
            <div className="quant">
              <Segmented
                label="Scale group"
                value={s.group}
                options={[
                  { value: "vector" as GroupChoice, label: "per vector" },
                  { value: 128 as GroupChoice, label: "128", disabled: s.headDim < 128 },
                  { value: 64 as GroupChoice, label: "64" },
                  { value: 32 as GroupChoice, label: "32" },
                ]}
                onChange={(g) => set({ group: g })}
              />
              <Segmented label="Scale" value={s.scaleBytes} options={[{ value: 2, label: "FP16" }, { value: 4, label: "FP32" }]} onChange={(v) => set({ scaleBytes: v as 2 | 4 })} />
              <Segmented
                label="Zero point"
                value={s.zeroPointBytes}
                options={[
                  { value: 0, label: "none" },
                  { value: 1, label: "1 B" },
                  { value: 2, label: "2 B" },
                ]}
                onChange={(v) => set({ zeroPointBytes: v as 0 | 1 | 2 })}
              />
            </div>
          ) : null}

          {!check.ok ? (
            <div className="errors" role="alert">
              {check.errors.map((e) => (
                <p key={e.field}>{e.message}</p>
              ))}
              <p>Showing the last valid configuration.</p>
            </div>
          ) : null}
        </aside>

        <section className="machine" aria-label="KV cache machine">
          <KvCacheMachine
            ref={machine}
            config={config}
            promptTokens={Math.min(s.promptTokens, config.contextLength)}
            focus={focus}
            onFocus={setPointed}
            onBatch={(batchSize) => set({ batchSize })}
            onCycleAttention={cycleAttention}
          />
        </section>

        {learning ? (
          <KvLesson s={s} config={config} gqa={gqa} set={set} loadPreset={(id) => setS((prev) => fromPreset(id, prev))} machine={machine} setFocus={setTaught} onClose={() => go("kv-cache")} />
        ) : null}
      </div>

      <div className="below">
        <Formula config={config} focus={focus} setFocus={setPointed} />
        <Comparison
          s={s}
          gqa={gqa}
          onPick={(numKvHeads, precision) => set({ numKvHeads, precision, ...quantDefaults(precision) })}
          current={estimate.totalBytes}
        />
      </div>
      </>
      ) : null}
    </div>
  );
}

/* ── Formula, with the live numbers substituted ─────────────────────── */

const TERM_NOTE: Record<Concept, (c: KvCacheConfig) => string> = {
  pair: () => "2: every token stores a key and a value. In the figure: the K card and the V card.",
  layers: (c) => `L = ${c.numLayers}: each layer keeps its own keys and values, so every card holds ${c.numLayers} layers' worth.`,
  batch: (c) => `B = ${c.batchSize}: each concurrent request has its own cache. In the figure: the ${c.batchSize} drawer${c.batchSize === 1 ? "" : "s"} in use.`,
  tokens: (c) => `S = ${c.contextLength.toLocaleString("en-US")}: one more card pair per token. In the figure: the length of the stack.`,
  heads: (c) => `H_kv = ${c.numKvHeads}: one key and value vector per KV head. In the figure: the tabs on the newest cards.`,
  bytes: (c) => `Bytes per vector: ${c.headDim} numbers at ${c.precision}${isQuantized(c.precision) ? ", plus scales and zero points (the shaded band)" : ""}.`,
};

/** A formula term that lights up its part of the figure, and is lit when that part is pointed at. */
function Term({ concept, focus, setFocus, children }: { concept: Concept; focus: Concept | null; setFocus: (c: Concept | null) => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      className="term"
      data-on={focus === concept ? "" : undefined}
      onPointerEnter={() => setFocus(concept)}
      onPointerLeave={() => setFocus(null)}
      onFocus={() => setFocus(concept)}
      onBlur={() => setFocus(null)}
    >
      {children}
    </button>
  );
}

function Formula({ config, focus, setFocus }: { config: KvCacheConfig; focus: Concept | null; setFocus: (c: Concept | null) => void }) {
  const term = { focus, setFocus };
  const e = estimateKvCache(config);
  const { numLayers: L, numKvHeads: H, headDim: D, batchSize: B, contextLength: S, precision } = config;
  const v = vectorStorage(precision, D, config.quantization);
  const q = isQuantized(precision) ? (config.quantization ?? defaultQuantization(precision, D)) : null;
  const n = (x: number) => x.toLocaleString("en-US");
  return (
    <section className="panel formula" aria-labelledby="formula-title">
      <h2 id="formula-title">
        KV = <Term concept="pair" {...term}>2</Term> × <Term concept="layers" {...term}>L</Term> × <Term concept="batch" {...term}>B</Term> ×{" "}
        <Term concept="tokens" {...term}>S</Term> ×{" "}
        <Term concept="heads" {...term}>
          H<sub>kv</sub>
        </Term>{" "}
        × <Term concept="bytes" {...term}>bytes per vector</Term> <span className="tag">calculated</span>
      </h2>
      <p className="term-note" aria-live="polite">
        {focus ? TERM_NOTE[focus](config) : "Point at a term to find it in the figure, or at a part of the figure to find its term."}
      </p>
      <dl>
        <dt>bytes per vector</dt>
        {q ? (
          <dd>
            ⌈{D} × {q.bitsPerElement} / 8⌉ payload + ⌈{D} / {q.groupSize}⌉ groups × ({q.scaleBytes} + {q.zeroPointBytes}) B = {v.payloadBytes} + {v.metadataBytes} = <b>{v.totalBytes} B</b>
          </dd>
        ) : (
          <dd>
            {D} × {v.totalBytes / D} B = <b>{v.totalBytes} B</b>
          </dd>
        )}
        <dt>per token</dt>
        <dd>
          2 (K and V) × {L} layers × {H} KV heads × {v.totalBytes} B = <b>{formatBytes(e.bytesPerToken)}</b>
        </dd>
        <dt>per request</dt>
        <dd>
          {formatBytes(e.bytesPerToken)} × {n(S)} tokens = <b>{formatBytes(e.bytesPerRequest)}</b>
        </dd>
        <dt>batch</dt>
        <dd>
          {formatBytes(e.bytesPerRequest)} × {B} requests = <b>{formatBytes(e.totalBytes)}</b>
        </dd>
        {q ? (
          <>
            <dt>vs nominal {NOMINAL_BITS[precision]}-bit</dt>
            <dd>
              {formatBytes(e.nominalBytes)} if every element took exactly {NOMINAL_BITS[precision]} bits: metadata adds <b>{(e.overheadRatio * 100).toFixed(1)}%</b>
            </dd>
          </>
        ) : null}
      </dl>
      <p className="note">
        Assumes the cache is allocated for the full context of every request. Real engines (vLLM's PagedAttention, for example) allocate in blocks as tokens arrive, so a request uses roughly its
        current length rounded up to a block. That is modelled in a later module.
      </p>
    </section>
  );
}

/* ── Attention × precision comparison ───────────────────────────────── */

function Comparison({ s, gqa, current, onPick }: { s: LabState; gqa: number | null; current: number; onPick: (kvHeads: number, p: Precision) => void }) {
  const rows: { label: string; heads: number | null }[] = [
    { label: `MHA · ${s.numHeads}`, heads: s.numHeads <= CONTROL_RANGES.numKvHeads.max ? s.numHeads : null },
    { label: gqa ? `GQA · ${gqa}` : "GQA", heads: gqa },
    { label: "MQA · 1", heads: 1 },
  ];
  const base = { numLayers: s.numLayers, headDim: s.headDim, batchSize: s.batchSize, contextLength: s.contextLength };
  return (
    <section className="panel compare" aria-labelledby="compare-title">
      <h2 id="compare-title">
        Batch total by attention and precision <span className="tag">calculated</span>
      </h2>
      <table>
        <thead>
          <tr>
            <th scope="col">KV heads</th>
            {PRECISIONS.map((p) => (
              <th key={p} scope="col">
                {p}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <th scope="row">{row.label}</th>
              {PRECISIONS.map((p) => {
                if (row.heads === null) return <td key={p} className="na">—</td>;
                const total = estimateKvCache({ ...base, numKvHeads: row.heads, precision: p }).totalBytes;
                const here = row.heads === s.numKvHeads && p === s.precision;
                return (
                  <td key={p} aria-current={here ? "true" : undefined}>
                    <button type="button" onClick={() => onPick(row.heads!, p)} title={`${(total / current).toFixed(2)}× the current setting`}>
                      {formatBytes(total, 1)}
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        {s.numLayers} layers · D {s.headDim} · {s.contextLength.toLocaleString("en-US")} tokens · batch {s.batchSize}. INT8 and INT4 use the default schemes (INT8: one FP16 scale per vector; INT4: groups of
        32 with FP16 scale and zero point). Click a cell to load it.
      </p>
    </section>
  );
}
