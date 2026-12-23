import * as React from "react";
import type { KvCacheConfig, Precision } from "@glassbox/shared-types";
import { CONTROL_RANGES, MODEL_PRESETS, estimateKvCache, formatBytes, isQuantized, vectorStorage, type ModelPresetId } from "@glassbox/inference-core";
import { LessonEnd } from "../components/Path";
import type { KvCacheMachineHandle } from "../machines/kv-cache/KvCacheMachine";
import type { Concept } from "../machines/kv-cache/model";
import { quantDefaults, type LabState } from "./KvCachePage";

/** "As many tokens as fit": the machine clamps to the context length, whatever it currently is. */
const FULL = Number.MAX_SAFE_INTEGER;

interface LessonProps {
  s: LabState;
  config: KvCacheConfig;
  gqa: number | null;
  set: (patch: Partial<LabState>) => void;
  loadPreset: (id: ModelPresetId) => void;
  machine: React.RefObject<KvCacheMachineHandle | null>;
  /** Part of the figure this step is about; stays lit while the step is open. */
  setFocus: (concept: Concept | null) => void;
  onClose: () => void;
}

/** A button that changes the real machine. `on` marks the choice that is currently set. */
function Try({ children, onClick, on }: { children: React.ReactNode; onClick: () => void; on?: boolean }) {
  return (
    <button type="button" className="try" aria-pressed={on} onClick={onClick}>
      {children}
    </button>
  );
}

interface Step {
  title: string;
  focus: Concept | null;
  body: React.ReactNode;
  tries?: React.ReactNode;
  watch?: string;
}

const n = (x: number) => x.toLocaleString("en-US");

export function KvLesson({ s, config, gqa, set, loadPreset, machine, setFocus, onClose }: LessonProps) {
  const [at, setAt] = React.useState(0);
  const e = estimateKvCache(config);
  const { numLayers: L, numKvHeads: H, headDim: D, batchSize: B, contextLength: S, precision } = config;
  const vector = vectorStorage(precision, D, config.quantization);
  const perToken = formatBytes(e.bytesPerToken);
  const perRequest = formatBytes(e.bytesPerRequest);
  const m = () => machine.current;
  const canMha = s.numHeads <= CONTROL_RANGES.numKvHeads.max;
  const int4 = vectorStorage("INT4", D).totalBytes;
  const fp16 = vectorStorage("FP16", D).totalBytes;
  const setPrecision = (p: Precision) => set({ precision: p, ...quantDefaults(p) });
  const setContext = (contextLength: number) => {
    set({ contextLength, promptTokens: Math.min(s.promptTokens, contextLength) });
    m()?.hold(FULL);
  };

  const steps: Step[] = [
    {
      title: "Why keep anything at all?",
      focus: null,
      body: (
        <>
          <p>
            A language model writes one token at a time. To choose the next one, every layer runs attention: the newest token's <b>query</b> is compared with a <b>key</b> for each earlier token, and
            the matching <b>values</b> are blended in.
          </p>
          <p>
            An earlier token never looks at later ones, so its key and value do not change once computed. Engines keep them and compute only the new token's. That store is the <b>KV cache</b>.
          </p>
          <p>Without it, step n would re-run the model over all n tokens. With it, each step does one token of work, and pays for that in memory.</p>
        </>
      ),
      tries: <Try onClick={() => m()?.play()}>Watch one request</Try>,
      watch: "The drawer fills as tokens arrive. When a request finishes, its cache is freed: press Empty under the figure to see that.",
    },
    {
      title: "One token, two cards",
      focus: "pair",
      body: (
        <>
          <p>
            For every token, each layer stores one key vector and one value vector per KV head. This model has {L} layers and {H} KV head{H === 1 ? "" : "s"}; each vector is {D} numbers long.
          </p>
          <p className="sum">
            2 × {L} × {H} × {vector.totalBytes} B = <b>{perToken}</b> per token
          </p>
          <p>In the figure that is one K card and one V card, standing at the front of the stack.</p>
        </>
      ),
      tries: (
        <>
          <Try onClick={() => m()?.hold(0)}>Empty the drawer</Try>
          <Try onClick={() => m()?.step(1)}>File one token</Try>
        </>
      ),
      watch: `The readout in the corner rises by exactly ${perToken} per token.`,
    },
    {
      title: "Prefill, then decode",
      focus: "tokens",
      body: (
        <>
          <p>
            The prompt is processed in a single pass called <b>prefill</b>: all {n(Math.min(s.promptTokens, S))} prompt tokens are filed at once. That pass is most of the wait before the first word
            appears.
          </p>
          <p>
            <b>Decode</b> then produces one token per step, and each step files exactly one more pair of cards.
          </p>
        </>
      ),
      tries: (
        <>
          <Try onClick={() => m()?.hold(s.promptTokens)}>Prefill the prompt</Try>
          <Try onClick={() => m()?.step(1)}>One decode step</Try>
          <Try onClick={() => m()?.play()}>Play it through</Try>
        </>
      ),
      watch: "Prefill is one jump. Decode creeps: one card pair per step.",
    },
    {
      title: "Longer context, longer stack",
      focus: "tokens",
      body: (
        <>
          <p>The cache grows in a straight line with the number of tokens: twice the context, twice the bytes.</p>
          <p className="sum">
            {perToken} × {n(S)} tokens = <b>{perRequest}</b> per request
          </p>
        </>
      ),
      tries: (
        <>
          {[2048, 8192, 32768].map((c) => (
            <Try key={c} on={S === c} onClick={() => setContext(c)}>
              {n(c)} tokens
            </Try>
          ))}
        </>
      ),
      watch: "The range knob. When a request outgrows the ruler, the knob clicks to a range 4× larger and the ruler rescales, so the drawing is always to scale.",
    },
    {
      title: "Every request needs its own drawer",
      focus: "batch",
      body: (
        <>
          <p>The model's weights are loaded once and shared by every request. The KV cache is not shared: each request in the batch keeps its own.</p>
          <p className="sum">
            {perRequest} × {B} request{B === 1 ? "" : "s"} = <b>{formatBytes(e.totalBytes)}</b>
          </p>
          <p>This is the usual reason a GPU runs out of memory under load, and why serving engines limit how many requests run at once.</p>
        </>
      ),
      tries: (
        <>
          {[1, 8, 32, 64].map((b) => (
            <Try key={b} on={B === b} onClick={() => set({ batchSize: b })}>
              {b} request{b === 1 ? "" : "s"}
            </Try>
          ))}
        </>
      ),
      watch: "The cabinet: one lit drawer per request. You can also click any drawer to set the batch.",
    },
    {
      title: "Sharing heads: MHA, GQA, MQA",
      focus: "heads",
      body: (
        <>
          <p>
            Multi-head attention (<b>MHA</b>) keeps a separate key and value for each of the {s.numHeads} query heads. Grouped-query attention (<b>GQA</b>) lets several query heads share one KV head.
            Multi-query attention (<b>MQA</b>) shares a single KV head among all of them.
          </p>
          <p className="sum">
            {H} KV head{H === 1 ? "" : "s"} for {s.numHeads} query heads: <b>{H === s.numHeads ? "no saving" : `${(s.numHeads / H).toFixed(s.numHeads % H ? 1 : 0)}× smaller than MHA`}</b>
          </p>
          <p>Real examples: Llama 2 7B uses MHA, Llama 3 8B uses GQA with 8 KV heads, Falcon 7B uses MQA.</p>
        </>
      ),
      tries: (
        <>
          <Try on={H === s.numHeads} onClick={() => canMha && set({ numKvHeads: s.numHeads })}>
            MHA · {s.numHeads}
          </Try>
          {gqa ? (
            <Try on={H === gqa} onClick={() => set({ numKvHeads: gqa })}>
              GQA · {gqa}
            </Try>
          ) : null}
          <Try on={H === 1 && s.numHeads !== 1} onClick={() => set({ numKvHeads: 1 })}>
            MQA · 1
          </Try>
          {(["llama2-7b", "llama3-8b", "falcon-7b"] as const).map((id) => (
            <Try key={id} on={s.preset === id} onClick={() => loadPreset(id)}>
              {MODEL_PRESETS[id].name.split(" shape")[0]}
            </Try>
          ))}
        </>
      ),
      watch: "The tabs on the newest cards: one per KV head. Clicking the tabs in the figure also steps through the three kinds.",
    },
    {
      title: "Smaller numbers",
      focus: "bytes",
      body: (
        <>
          <p>
            Each number in a vector can be stored in fewer bits. FP16 is half of FP32. INT8 and INT4 go further by quantizing, but they must also store a <b>scale</b> (and sometimes a{" "}
            <b>zero point</b>) for each group of numbers, to turn the small integers back into values.
          </p>
          <p className="sum">
            {precision}: <b>{vector.totalBytes} B</b> per vector
            {isQuantized(precision) ? ` = ${vector.payloadBytes} values + ${vector.metadataBytes} metadata (+${(e.overheadRatio * 100).toFixed(1)}%)` : ""}
          </p>
          <p>
            So the saving is less than the bit count suggests. At D = {D} with the default schemes, INT4 is {(fp16 / int4).toFixed(1)}× smaller than FP16, not 4×.
          </p>
        </>
      ),
      tries: (
        <>
          {(["FP32", "FP16", "INT8", "INT4"] as const).map((p) => (
            <Try key={p} on={precision === p} onClick={() => setPrecision(p)}>
              {p}
            </Try>
          ))}
        </>
      ),
      watch: "With INT8 or INT4, a shaded band appears on each card: the share that is metadata rather than values.",
    },
    {
      title: "What this picture leaves out",
      focus: null,
      body: (
        <>
          <p>
            <b>Reserved versus used.</b> These totals assume every request reserves its full context. Engines such as vLLM hand out fixed-size blocks as tokens arrive (PagedAttention), so a short
            request uses less.
          </p>
          <p>
            <b>Sharing.</b> Requests that start with the same text, such as a system prompt, can share those cards (prefix caching).
          </p>
          <p>
            <b>The GPU's limit.</b> The cache competes with the model's weights and working memory for the same GPU memory. That is the next machine in this lab.
          </p>
          <p className="sum">
            KV = 2 × L × B × S × H<sub>kv</sub> × bytes per vector = <b>{formatBytes(e.totalBytes)}</b>
          </p>
        </>
      ),
      tries: <Try onClick={() => loadPreset("llama3-8b")}>Reset to the Llama-3-8B shape</Try>,
    },
  ];

  const step = steps[at]!;
  React.useEffect(() => {
    setFocus(step.focus);
    return () => setFocus(null);
  }, [step.focus, setFocus]);

  return (
    <aside className="panel lesson" aria-label="Lesson: how the KV cache works">
      <header className="lesson-head">
        <span>
          Lesson · {at + 1} / {steps.length}
        </span>
        <button type="button" className="lesson-close" onClick={onClose} aria-label="Close the lesson">
          Close
        </button>
      </header>
      <h2 className="lesson-title">{step.title}</h2>
      <div className="lesson-body">{step.body}</div>
      {step.tries ? (
        <div className="lesson-try">
          <span className="lesson-label">Try it on the machine</span>
          <div className="tries">{step.tries}</div>
        </div>
      ) : null}
      {step.watch ? (
        <p className="lesson-watch">
          <span className="lesson-label">Watch</span>
          {step.watch}
        </p>
      ) : null}
      <nav className="lesson-nav" aria-label="Lesson steps">
        <button type="button" onClick={() => setAt((i) => i - 1)} disabled={at === 0}>
          ← Back
        </button>
        <span className="lesson-dots">
          {steps.map((item, i) => (
            <button key={item.title} type="button" aria-label={`Step ${i + 1}: ${item.title}`} aria-current={i === at ? "step" : undefined} onClick={() => setAt(i)} />
          ))}
        </span>
        <button type="button" data-primary="" onClick={() => setAt((i) => i + 1)} disabled={at === steps.length - 1}>
          Next →
        </button>
      </nav>
      {at === steps.length - 1 ? <LessonEnd /> : null}
    </aside>
  );
}
