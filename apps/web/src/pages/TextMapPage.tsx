import * as React from "react";
import type { Precision } from "@glassbox/shared-types";
import { MODEL_PRESETS } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { TEXT_ORDER, TEXT_PRESETS, TEXT_TRACK, defaultTextCtx, type TextCtx, type TextPresetId } from "../study/text";
import { TrackPage } from "./TrackPage";

/** Room left for generated tokens, so prompt + output always fits the model's context. */
const OUTPUT_ROOM = 512;

export function TextMapPage({ stage }: { stage: string | null }) {
  const [ctx, setCtx] = React.useState<TextCtx>(() => defaultTextCtx());
  const set = (patch: Partial<TextCtx>) => setCtx((prev) => ({ ...prev, ...patch }));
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
          onChange={(e) => {
            const preset = e.target.value as TextPresetId;
            const model = MODEL_PRESETS[preset];
            setCtx((prev) => ({ ...prev, preset, model, prompt: Math.min(prev.prompt, model.maxContextLength - OUTPUT_ROOM) }));
          }}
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

  return (
    <TrackPage
      track={TEXT_TRACK}
      order={TEXT_ORDER}
      ctx={ctx}
      stage={stage}
      eyebrow="Model architecture · Map · Text generation"
      title="From prompt to next token: every stage of an LLM on one map."
      lede="Open a stage to see what it does, its sizes for the model you choose, and the questions an interviewer asks about it. Switch between prefill and a decode step to see which shapes change."
      controls={controls}
      frameNote={`× ${ctx.model.numLayers} LAYERS`}
      mapLabel="Text generation pipeline: tokenizer, embedding, repeated transformer block with attention and MLP, output layer, sampling, and the loop back."
    />
  );
}
