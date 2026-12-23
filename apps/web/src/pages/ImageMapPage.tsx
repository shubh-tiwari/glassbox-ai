import * as React from "react";
import { Segmented, Slider } from "../components/controls";
import { IMAGE_ORDER, IMAGE_PRESETS, IMAGE_PRESET_IDS, IMAGE_SIZES, IMAGE_TRACK, defaultImageCtx, type ImageCtx, type ImagePresetId } from "../study/image";
import { TrackPage } from "./TrackPage";

export function ImageMapPage({ stage }: { stage: string | null }) {
  const [ctx, setCtx] = React.useState<ImageCtx>(() => defaultImageCtx());
  const set = (patch: Partial<ImageCtx>) => setCtx((prev) => ({ ...prev, ...patch }));

  const controls = (
    <>
      <div className="ctl">
        <div className="ctl-head">
          <label htmlFor="image-preset">Pipeline shape</label>
        </div>
        <select id="image-preset" value={ctx.preset} onChange={(e) => setCtx(defaultImageCtx(e.target.value as ImagePresetId))}>
          {IMAGE_PRESET_IDS.map((id) => (
            <option key={id} value={id}>
              {IMAGE_PRESETS[id].name} ({IMAGE_PRESETS[id].denoiser})
            </option>
          ))}
        </select>
      </div>
      <Segmented<number> label="Image size" value={ctx.size} options={IMAGE_SIZES.map((size) => ({ value: size, label: `${size}²` }))} onChange={(size) => set({ size })} />
      <Slider label="Sampler steps" value={ctx.steps} min={1} max={100} onChange={(steps) => set({ steps })} />
      <Segmented<"two" | "one">
        label="Guidance"
        value={ctx.twoPass ? "two" : "one"}
        options={[
          { value: "two", label: "CFG · 2 passes", title: "Classifier-free guidance: with and without the prompt" },
          { value: "one", label: "1 pass", title: "No guidance, or a guidance-distilled model" },
        ]}
        onChange={(mode) => set({ twoPass: mode === "two" })}
      />
      {ctx.twoPass ? <Slider label="Guidance scale" value={ctx.scale} min={1} max={15} step={0.5} display={ctx.scale.toFixed(1)} onChange={(scale) => set({ scale })} /> : null}
    </>
  );

  return (
    <TrackPage
      track={IMAGE_TRACK}
      order={IMAGE_ORDER}
      ctx={ctx}
      stage={stage}
      eyebrow="Model architecture · Map · Image generation"
      title="From prompt to pixels: every stage of a diffusion model on one map."
      lede="Open a stage to see what it does, its sizes for the pipeline you choose, and the questions an interviewer asks about it. Three stages include a small diffusion model you can run and solve exactly."
      controls={controls}
      frameNote={`× ${ctx.steps} STEPS`}
      mapLabel="Image generation pipeline: text encoder and start noise feed a denoising loop of denoiser, guidance and sampler step, followed by the VAE decoder."
    />
  );
}
