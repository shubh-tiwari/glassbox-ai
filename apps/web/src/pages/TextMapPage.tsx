import * as React from "react";
import type { Precision } from "@glassbox/shared-types";
import { MODEL_PRESETS } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { TEXT_ORDER, TEXT_PRESETS, TEXT_TRACK, defaultTextCtx, type TextCtx, type TextPresetId } from "../study/text";
import type { LessonStep } from "../components/Lesson";
import { EXERCISES } from "../practice-files";
import { TrackPage, openStage, type MapGuide } from "./TrackPage";

/** Room left for generated tokens, so prompt + output always fits the model's context. */
const OUTPUT_ROOM = 512;

export function TextMapPage({ tab }: { tab: string | null }) {
  const [ctx, setCtx] = React.useState<TextCtx>(() => defaultTextCtx());
  const set = (patch: Partial<TextCtx>) => setCtx((prev) => ({ ...prev, ...patch }));
  const choose = (preset: TextPresetId) => {
    const model = MODEL_PRESETS[preset];
    setCtx((prev) => ({ ...prev, preset, model, prompt: Math.min(prev.prompt, model.maxContextLength - OUTPUT_ROOM) }));
  };
  const promptMax = ctx.model.maxContextLength - OUTPUT_ROOM;

  const controls = (
    <>
      <div className="ctl">
        <div className="ctl-head">
          <label htmlFor="text-preset">Model shape</label>
        </div>
        <select
          id="text-preset"
          value={ctx.preset}
          onChange={(e) => choose(e.target.value as TextPresetId)}
        >
          {TEXT_PRESETS.map((id) => (
            <option key={id} value={id}>
              {MODEL_PRESETS[id].name}
            </option>
          ))}
        </select>
      </div>
      <Segmented<TextCtx["phase"]>
        label="Pass"
        value={ctx.phase}
        options={[
          { value: "prefill", label: "Prefill", title: "The whole prompt in one pass" },
          { value: "decode", label: "Decode step", title: "One new token, reading the cache" },
        ]}
        onChange={(phase) => set({ phase })}
      />
      <Slider label="Prompt tokens" value={ctx.prompt} min={16} max={promptMax} step={16} onChange={(prompt) => set({ prompt })} />
      {ctx.phase === "decode" ? <Slider label="Generated so far" value={ctx.generated} min={0} max={OUTPUT_ROOM - 1} onChange={(generated) => set({ generated })} /> : null}
      <Slider label="Requests in the batch" value={ctx.batch} min={1} max={64} onChange={(batch) => set({ batch })} />
      <Segmented<Precision>
        label="Precision"
        value={ctx.precision}
        options={(["FP32", "FP16", "INT8", "INT4"] as const).map((p) => ({ value: p, label: p }))}
        onChange={(precision) => set({ precision })}
      />
    </>
  );

  const lesson = (map: MapGuide): LessonStep[] => [
    {
      title: "One trip through the map gives one token",
      body: (
        <>
          <p>
            A language model does one thing: it reads a text and scores <b>every possible next token</b>. Everything on this map is one such trip.
          </p>
          <p>The dashed frame is one block. The model repeats it {ctx.model.numLayers} times, each time with different weights.</p>
        </>
      ),
      tries: [{ label: "Follow the data", run: map.follow }],
      watch: "The label that travels along says what the text is at that point: ids, vectors, scores, and at last one new token.",
    },
    {
      title: "Words become vectors",
      body: (
        <>
          <p>
            The <b>tokenizer</b> cuts the text into pieces and gives each one a number. The <b>embedding</b> swaps each number for a row of a large table: {ctx.model.hiddenSize.toLocaleString("en-US")} numbers that the
            model can calculate with.
          </p>
          <p>So far each token knows only itself.</p>
        </>
      ),
      tries: [openStage(map, "tokenize", "Tokenizer"), openStage(map, "embed", "Embedding")],
      watch: "The open stage is outlined on the map and explained below it.",
    },
    {
      title: "In attention, tokens read from each other",
      body: (
        <>
          <p>
            “Bank” means one thing after “river” and another after “savings”. <b>Attention</b> lets each token fetch what it needs from the tokens before it. It is the only place in the model where tokens
            meet.
          </p>
          <p>On its own it cannot tell which word came first, so <b>positions</b> are mixed into it.</p>
        </>
      ),
      tries: [openStage(map, "attention", "Attention"), openStage(map, "rope", "Positions")],
    },
    {
      title: "In the MLP, each token is on its own",
      body: (
        <>
          <p>
            The <b>MLP</b> works on what attention brought in, one token at a time. It holds most of the weights, and much of what the model knows: after “the capital of France is”, this is largely where
            “Paris” comes from.
          </p>
        </>
      ),
      tries: [
        openStage(map, "mlp", "MLP"),
        ...TEXT_PRESETS.slice(1).map((preset) => ({ label: MODEL_PRESETS[preset].name.split(" shape")[0]!, run: () => (map.open("mlp"), choose(preset)), on: ctx.preset === preset })),
      ],
      watch: "Compare the models: “Share of a block” below stays high in all of them.",
    },
    {
      title: "Parts only add, they never replace",
      body: (
        <>
          <p>
            One path runs straight through all blocks: the <b>residual stream</b>. Each part reads a normalized copy of it and adds its result back.
          </p>
          <p className="sum">x ← x + attention(norm(x)) · x ← x + mlp(norm(x))</p>
          <p>So the guess for the next word is refined from block to block. In the notebook you can watch it change from “cat” to “mat”.</p>
        </>
      ),
      tries: [openStage(map, "residual", "Residual stream"), openStage(map, "norm", "Norm")],
    },
    {
      title: "Scores, one choice, and again",
      body: (
        <>
          <p>
            The <b>LM head</b> turns the last vector into {ctx.model.vocabSize.toLocaleString("en-US")} scores, one per token. <b>Sampling</b> picks one of them. The choice is added to the text, and the next trip begins.
          </p>
          <p>
            The first trip reads the whole prompt: <b>prefill</b>. Every later one reads a single new token: a <b>decode step</b>. The rest comes from the KV cache.
          </p>
        </>
      ),
      tries: [
        { label: "Prefill", run: () => set({ phase: "prefill" }), on: ctx.phase === "prefill" },
        { label: "Decode step", run: () => set({ phase: "decode" }), on: ctx.phase === "decode" },
        openStage(map, "sample", "Sampling"),
        openStage(map, "kv", "KV cache"),
      ],
      watch: "Switch between the two and look at the sizes in the boxes: the number of tokens drops to 1, while attention still looks at all of them.",
    },
  ];

  return (
    <TrackPage
      track={TEXT_TRACK}
      order={TEXT_ORDER}
      ctx={ctx}
      tab={tab}
      title="From prompt to next token: every stage of an LLM on one map."
      lede="Open a stage to see what it does, its sizes for the model you choose, and the questions an interviewer asks about it. Switch between prefill and a decode step to see which shapes change."
      controls={controls}
      lesson={lesson}
      code={{
        title: "A whole language model in NumPy",
        body: (
          <>
            Every box on the map, in the order the data meets it. <code>build_model</code> sets the weights by hand, so that you can explain each guess; <code>forward</code> is one trip through the map. This
            is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.textModel}
      practiceStages={["residual", "head", "loop"]}
      frameNote={`× ${ctx.model.numLayers} LAYERS`}
      mapLabel="Text generation pipeline: tokenizer, embedding, repeated transformer block with attention and MLP, output layer, sampling, and the loop back."
    />
  );
}
