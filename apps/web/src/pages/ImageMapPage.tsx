import * as React from "react";
import { Segmented, Slider } from "../components/controls";
import { IMAGE_ORDER, IMAGE_PRESETS, IMAGE_PRESET_IDS, IMAGE_SIZES, IMAGE_TRACK, defaultImageCtx, type ImageCtx, type ImagePresetId } from "../study/image";
import { compressionRatio, denoiserPasses, latentShape } from "@glassbox/inference-core";
import type { LessonStep } from "../components/Lesson";
import { EXERCISES } from "../practice-files";
import { TrackPage, openStage, type MapGuide } from "./TrackPage";

export function ImageMapPage({ tab }: { tab: string | null }) {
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

  const shape = IMAGE_PRESETS[ctx.preset];
  const latent = latentShape(ctx.size, ctx.size, shape.vaeFactor, shape.latentChannels);
  const lesson = (map: MapGuide): LessonStep[] => [
    {
      title: "A picture is found in noise",
      body: (
        <>
          <p>
            An image model does not paint from left to right. It starts with <b>pure noise</b> and cleans all of it up a little at a time, until a picture is left.
          </p>
          <p>The dashed frame is the loop. Here it runs {ctx.steps} times for one image.</p>
        </>
      ),
      tries: [{ label: "Follow the data", run: map.follow }],
      watch: "The prompt and the noise go in on the left. The data goes around the loop, and leaves it only when it is clean.",
    },
    {
      title: "The prompt becomes vectors, once",
      body: (
        <>
          <p>
            The <b>text encoder</b> is a language model that does not write. It only reads the prompt and turns it into vectors.
          </p>
          <p>It runs once per image. The denoiser looks at its result in every step.</p>
        </>
      ),
      tries: [openStage(map, "text-enc", "Text encoder")],
    },
    {
      title: "All the work happens on a small copy",
      body: (
        <>
          <p>
            An image of {ctx.size.toLocaleString("en-US")} × {ctx.size.toLocaleString("en-US")} pixels has {(3 * ctx.size * ctx.size).toLocaleString("en-US")} numbers. The model works on a <b>latent</b> with {latent.values.toLocaleString("en-US")} instead,{" "}
            {compressionRatio(ctx.size, ctx.size, latent)} times fewer.
          </p>
          <p>
            Only at the very end does the <b>VAE decoder</b> turn it into pixels.
          </p>
        </>
      ),
      tries: [
        ...([512, 1024, 2048] as const).map((size) => ({ label: `${size}²`, run: () => set({ size }), on: ctx.size === size })),
        openStage(map, "vae", "VAE decoder"),
      ],
      watch: "Double the side, and the latent in the boxes becomes four times as large.",
    },
    {
      title: "The denoiser says what is noise",
      body: (
        <>
          <p>
            The <b>denoiser</b> is the large network here. It gets the noisy latent, the vectors of the prompt and the noise level, and predicts which part is noise.
          </p>
          <p>In strong noise many pictures are possible, so its best guess is a blurred mean of them. That is why nobody jumps straight to the end.</p>
        </>
      ),
      tries: [openStage(map, "denoiser", "Denoiser"), openStage(map, "schedule", "Noise level")],
    },
    {
      title: "Small steps, and a new look after each",
      body: (
        <>
          <p>
            The <b>sampler</b> goes only part of the way toward the guess. With a little less noise, the next guess is sharper. Rough shapes are settled first, details last.
          </p>
          <p>More steps cost more time, and after a few dozen they hardly improve the picture.</p>
        </>
      ),
      tries: [openStage(map, "step", "Sampler"), ...[4, 28, 50].map((steps) => ({ label: `${steps} steps`, run: () => set({ steps }), on: ctx.steps === steps }))],
      watch: "The number of passes in “Inference cost” on the map follows the number of steps.",
    },
    {
      title: "Guidance makes it follow the prompt",
      body: (
        <>
          <p>
            With <b>guidance</b> the denoiser guesses twice: with the prompt and without. The difference is what the prompt asks for, and the sampler goes further in that direction.
          </p>
          <p className="sum">without + scale × (with − without)</p>
          <p>The price is twice the work and, at a high scale, less variety. You can see that in the notebook.</p>
        </>
      ),
      tries: [
        openStage(map, "cfg", "Guidance"),
        { label: "2 passes", run: () => set({ twoPass: true }), on: ctx.twoPass },
        { label: "1 pass", run: () => set({ twoPass: false }), on: !ctx.twoPass },
      ],
      watch: `Now: ${ctx.steps} steps × ${ctx.twoPass ? 2 : 1} = ${denoiserPasses(ctx.steps, ctx.twoPass)} passes of the denoiser for one image.`,
    },
  ];

  return (
    <TrackPage
      track={IMAGE_TRACK}
      order={IMAGE_ORDER}
      ctx={ctx}
      tab={tab}
      title="From prompt to pixels: every stage of a diffusion model on one map."
      lede="Open a stage to see what it does, its sizes for the pipeline you choose, and the questions an interviewer asks about it. Three stages include a small diffusion model you can run and solve exactly."
      controls={controls}
      lesson={lesson}
      code={{
        title: "A whole image generator in NumPy",
        body: (
          <>
            Every box on the map, in small: a prompt, noise, a denoiser, guidance, a sampler and a decoder. It knows only 72 pictures, so the best denoiser can be calculated and nothing has to be trained. This
            is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.imageModel}
      practiceStages={["text-enc", "noise", "vae"]}
      frameNote={`× ${ctx.steps} STEPS`}
      mapLabel="Image generation pipeline: text encoder and start noise feed a denoising loop of denoiser, guidance and sampler step, followed by the VAE decoder."
    />
  );
}
