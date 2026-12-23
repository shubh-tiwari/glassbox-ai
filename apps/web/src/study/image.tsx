import { cfgCombine, compressionRatio, denoiserPasses, ditTokens, latentShape, type LatentShape } from "@glassbox/inference-core";
import { DenoiseToy } from "./minis";
import type { JourneyLeg, MapLayout, Point, Stage, Track } from "./types";

/**
 * Pipeline shapes from published model descriptions. Only the shapes are used:
 * no weights are loaded and no image is generated. Parameter counts are the
 * published, rounded figures and are not calculated here.
 */
export const IMAGE_PRESETS = {
  sd15: {
    name: "Stable Diffusion 1.5 shape",
    denoiser: "U-Net",
    params: "about 0.86 B",
    latentChannels: 4,
    vaeFactor: 8,
    patch: null,
    size: 512,
    steps: 50,
    scale: 7.5,
    twoPass: true,
    objective: "noise prediction (ε)",
    encoders: "CLIP ViT-L/14",
    textShape: "77 tokens × 768",
    textShort: "77 × 768",
    conditioning: "cross-attention inside the U-Net",
  },
  sdxl: {
    name: "SDXL shape",
    denoiser: "U-Net",
    params: "about 2.6 B",
    latentChannels: 4,
    vaeFactor: 8,
    patch: null,
    size: 1024,
    steps: 50,
    scale: 5,
    twoPass: true,
    objective: "noise prediction (ε)",
    encoders: "CLIP ViT-L + OpenCLIP ViT-bigG",
    textShape: "77 tokens × 2,048",
    textShort: "77 × 2,048",
    conditioning: "cross-attention inside the U-Net",
  },
  sd3: {
    name: "SD3 Medium shape",
    denoiser: "MMDiT",
    params: "about 2 B",
    latentChannels: 16,
    vaeFactor: 8,
    patch: 2,
    size: 1024,
    steps: 28,
    scale: 7,
    twoPass: true,
    objective: "rectified flow (velocity)",
    encoders: "CLIP-L + CLIP-G + T5-XXL",
    textShape: "CLIP + T5 tokens × 4,096",
    textShort: "tokens × 4,096",
    conditioning: "joint attention: text and image tokens in one sequence",
  },
  flux: {
    name: "FLUX.1-dev shape",
    denoiser: "DiT",
    params: "about 12 B",
    latentChannels: 16,
    vaeFactor: 8,
    patch: 2,
    size: 1024,
    steps: 28,
    scale: 3.5,
    twoPass: false,
    objective: "rectified flow (velocity)",
    encoders: "T5-XXL + CLIP-L",
    textShape: "T5 tokens × 4,096",
    textShort: "tokens × 4,096",
    conditioning: "joint attention: text and image tokens in one sequence",
  },
} as const;

export type ImagePresetId = keyof typeof IMAGE_PRESETS;
export const IMAGE_PRESET_IDS = Object.keys(IMAGE_PRESETS) as ImagePresetId[];
export const IMAGE_SIZES = [512, 768, 1024, 1536, 2048] as const;

export interface ImageCtx {
  readonly preset: ImagePresetId;
  /** Square image side, in pixels. */
  readonly size: number;
  readonly steps: number;
  /** Two denoiser passes per step (classifier-free guidance). */
  readonly twoPass: boolean;
  readonly scale: number;
}

export const defaultImageCtx = (preset: ImagePresetId = "sd3"): ImageCtx => {
  const p = IMAGE_PRESETS[preset];
  return { preset, size: p.size, steps: p.steps, twoPass: p.twoPass, scale: p.scale };
};

const n = (x: number) => x.toLocaleString("en-US");
const model = (c: ImageCtx) => IMAGE_PRESETS[c.preset];
const latentOf = (c: ImageCtx): LatentShape => latentShape(c.size, c.size, model(c).vaeFactor, model(c).latentChannels);
const dims = (z: LatentShape) => `${z.channels} × ${z.height} × ${z.width}`;
const tokensOf = (c: ImageCtx) => (model(c).patch ? ditTokens(latentOf(c), model(c).patch!) : null);
const passesOf = (c: ImageCtx) => denoiserPasses(c.steps, c.twoPass);
const isFlow = (c: ImageCtx) => model(c).objective.startsWith("rectified");

const stages: Stage<ImageCtx>[] = [
  {
    id: "text-enc",
    name: "Text encoder",
    role: "Turns the prompt into a sequence of vectors the denoiser can read. It runs once per image, not once per step.",
    shape: (c) => model(c).textShort,
    how: (c) => [
      `The prompt is tokenized and passed through one or more frozen, pretrained text encoders. This pipeline uses ${model(c).encoders}.`,
      "CLIP's text encoder was trained to match captions with images. It captures the overall subject and style well, but it is limited to 77 tokens and is weak on word order, counting and spelling. T5 is a general language-model encoder; adding it improves long, detailed prompts and text inside images.",
      "With classifier-free guidance a second prompt is encoded too: the empty prompt, or a negative prompt.",
    ],
    facts: (c) => [
      { label: "Encoders", value: model(c).encoders },
      { label: "Output", value: model(c).textShape },
      { label: "How the denoiser uses it", value: model(c).conditioning },
      { label: "Runs", value: `once per image; the denoiser then runs ${n(passesOf(c))} times` },
    ],
    now: "Early latent diffusion used a single CLIP encoder. SD3 and FLUX add T5-XXL, whose encoder is larger than SD3 Medium's denoiser, so it is often quantized or moved off the GPU once the prompt is encoded.",
    questions: [
      {
        id: "i-txt-1",
        kind: "concepts",
        q: "How does the prompt actually influence the image?",
        a: "The text encoder turns the prompt into a sequence of vectors. At every denoising step the denoiser attends to them: through cross-attention in a U-Net, or by putting text and image tokens in one sequence in newer transformers. Some models also add a single pooled text vector alongside the timestep.",
      },
      {
        id: "i-txt-2",
        kind: "theory",
        q: "Why did newer models add T5 next to CLIP?",
        a: "CLIP is trained contrastively to match whole captions to whole images. That gives good global meaning but poor handling of structure: which attribute belongs to which object, how many, what a sign should say. T5 is trained on language itself and keeps that structure. The cost is size: the T5-XXL encoder has several billion parameters.",
      },
      {
        id: "i-txt-3",
        kind: "systems",
        q: "How much of the latency and memory does the text encoder account for?",
        a: "Almost none of the latency: it runs once, and the denoiser runs tens of times. Memory is different: a large T5 can outweigh the denoiser. Common fixes are to quantize it, run it on the CPU, unload it after encoding, or cache embeddings for prompts that repeat.",
      },
    ],
  },
  {
    id: "noise",
    name: "Start noise",
    role: "The starting point: a latent filled with Gaussian noise. The seed decides it, and with it the image.",
    shape: (c) => dims(latentOf(c)),
    how: (c) => {
      const z = latentOf(c);
      return [
        `Generation does not start from a blank canvas but from random noise in the latent's shape: ${dims(z)} for a ${n(c.size)} × ${n(c.size)} image.`,
        "The same seed with the same prompt and settings gives the same image. A different seed gives a different image of the same prompt. With a deterministic sampler, this is the only randomness in the pipeline.",
        "Image-to-image starts from a real image's latent with noise mixed in, instead of from pure noise. How much noise is the “strength” setting.",
      ];
    },
    facts: (c) => {
      const z = latentOf(c);
      return [
        { label: "Latent", value: `${dims(z)} = ${n(z.values)} values` },
        { label: "Image", value: `3 × ${n(c.size)} × ${n(c.size)} = ${n(3 * c.size * c.size)} values` },
        { label: "Compression", value: `${compressionRatio(c.size, c.size, z)}× fewer values than the pixels` },
      ];
    },
    now: "Unchanged across model generations. What changed is the latent itself: 4 channels in SD 1.5 and SDXL, 16 in SD3 and FLUX.",
    compute: [
      {
        id: "i-noi-c1",
        kind: "systems",
        q: (c) => `A VAE downsamples each side by ${model(c).vaeFactor} and produces ${model(c).latentChannels} channels. How many numbers are in the latent of a ${n(c.size)} × ${n(c.size)} image?`,
        answer: (c) => latentOf(c).values,
        unit: "values",
        working: (c) => `${model(c).latentChannels} × (${n(c.size)} ÷ ${model(c).vaeFactor})² = ${dims(latentOf(c))}`,
      },
      {
        id: "i-noi-c2",
        kind: "concepts",
        q: (c) => `That latent (${dims(latentOf(c))}) stands for an RGB image of ${n(c.size)} × ${n(c.size)} pixels. How many times fewer values does the latent have?`,
        answer: (c) => compressionRatio(c.size, c.size, latentOf(c)),
        unit: "×",
        working: (c) => `3 × ${n(c.size)}² ÷ ${n(latentOf(c).values)}`,
      },
    ],
    questions: [
      {
        id: "i-noi-1",
        kind: "concepts",
        q: "Why does image generation start from noise?",
        a: "The model is trained to undo a process that gradually turns images into Gaussian noise. The end of that process is a distribution we can sample from directly. Starting there and reversing the process step by step gives a sample from the distribution of images.",
      },
      {
        id: "i-noi-2",
        kind: "systems",
        q: "What do you need to pin down to reproduce an image exactly?",
        a: "The seed, the prompt, the sampler and its step count, the guidance scale, the resolution, and the same model weights and precision. Even then, noise generated on the GPU and on the CPU differs, and some GPU operations are not bit-reproducible, so exact repeats usually need the same hardware and software.",
      },
      {
        id: "i-noi-3",
        kind: "concepts",
        q: "How do image-to-image and inpainting reuse this pipeline?",
        a: "Image-to-image encodes the input image, adds noise up to an intermediate level, and denoises from there, so the result keeps the input's layout. Inpainting does the same but only lets the masked region change, keeping the rest of the latent fixed at each step.",
      },
    ],
  },
  {
    id: "schedule",
    name: "Noise schedule",
    role: "Defines how much noise there is at each step, and tells the denoiser which noise level it is looking at.",
    shape: (c) => `t: 1 → 0 in ${c.steps}`,
    how: (c) => [
      "In training, a clean latent x₀ is mixed with noise ε at a random level t: x_t = α_t·x₀ + σ_t·ε. The schedule is the choice of α and σ over t.",
      isFlow(c)
        ? "This pipeline uses the rectified-flow schedule: a straight line, x_t = (1 − t)·x₀ + t·ε. At t = 1 it is all noise, at t = 0 all image."
        : "This pipeline uses a DDPM-style schedule with 1,000 training levels, in which the signal fades and the noise grows so that the total variance stays constant.",
      `At generation time, ${c.steps} levels are picked from high noise to none. The current level is turned into an embedding and fed into every block of the denoiser, because the right correction depends on how noisy the input is.`,
    ],
    facts: (c) => [
      { label: "Trained with", value: model(c).objective },
      { label: "Steps at generation", value: `${c.steps}` },
      { label: "Timestep enters as", value: "an embedding added in every block" },
    ],
    now: "SD 1.5 and SDXL use DDPM-style schedules with noise prediction. SD3 and FLUX use rectified flow, whose straighter paths need fewer steps, and shift the schedule toward more noise at higher resolutions.",
    mini: () => <DenoiseToy start={{ prompt: -1, scale: 1, steps: 20 }} />,
    questions: [
      {
        id: "i-sch-1",
        kind: "theory",
        q: "Write down the forward process and say what the network predicts.",
        a: "q(x_t | x₀) is Gaussian with mean α_t·x₀ and standard deviation σ_t, so x_t = α_t·x₀ + σ_t·ε can be sampled in one shot for any t. The network sees x_t and t and predicts the noise ε, the clean x₀, or a velocity that combines them. The three are interchangeable; they differ in how the loss is weighted over t.",
      },
      {
        id: "i-sch-2",
        kind: "theory",
        q: "What is the difference between DDPM and flow matching (rectified flow)?",
        a: "DDPM defines a chain of small noising steps and trains the network to predict the noise; sampling follows a curved path back. Flow matching defines a straight line between each image and a noise sample and trains the network to predict the velocity along it, ε − x₀. The loss is the same kind of regression, but the paths are straighter, so fewer sampler steps are needed.",
      },
      {
        id: "i-sch-3",
        kind: "concepts",
        q: "Why many small steps instead of one big one?",
        a: "From pure noise, the best single guess at the image is the average of everything it could be, which is a blur. Each small step commits to a little more detail and the next prediction is made from a less noisy input. Few-step models exist, but they are trained specifically to make large jumps.",
        follow: ["See it in the toy on this page: with 1 step and no prompt, every point lands in the centre, which is the average of the four blobs."],
      },
      {
        id: "i-sch-4",
        kind: "systems",
        q: "How do step count and sampler choice trade quality against latency?",
        a: "Latency is linear in steps. Quality improves quickly and then flattens, typically somewhere between 20 and 50 steps for a standard model. Higher-order samplers such as DPM-Solver++ reach the same quality in fewer steps. Distilled models reach it in 1 to 8.",
      },
    ],
  },
  {
    id: "denoiser",
    name: "Denoiser",
    role: "The large network. It looks at the noisy latent, the noise level and the text, and predicts what to remove. It runs at every step.",
    shape: (c) => (tokensOf(c) ? `${model(c).denoiser} · ${n(tokensOf(c)!)} tokens` : `${model(c).denoiser} · ${dims(latentOf(c))}`),
    how: (c) => [
      model(c).patch
        ? `This pipeline uses a diffusion transformer (${model(c).denoiser}). The latent is cut into ${model(c).patch} × ${model(c).patch} patches, each patch becomes a token, and the tokens go through ordinary transformer blocks. A ${n(c.size)}-pixel image is ${n(tokensOf(c)!)} tokens.`
        : "This pipeline uses a U-Net: convolutional blocks that shrink the latent step by step and then grow it back, with skip connections between matching sizes. Attention layers at the smaller sizes let distant parts of the image, and the text, influence each other.",
      `The text reaches the image through ${model(c).conditioning}. The timestep reaches every block as an added embedding.`,
      `The output has the same shape as the input latent: a prediction of the ${isFlow(c) ? "velocity" : "noise"} at every position.`,
    ],
    facts: (c) => {
      const tokens = tokensOf(c);
      return [
        { label: "Architecture", value: `${model(c).denoiser}, ${model(c).params} parameters (published figure)` },
        { label: "Input and output", value: dims(latentOf(c)) },
        ...(tokens ? [{ label: "Image tokens", value: `(${latentOf(c).width} ÷ ${model(c).patch})² = ${n(tokens)}` }, { label: "Token pairs in self-attention", value: `${n(tokens)}² = ${n(tokens * tokens)} per layer` }] : []),
        { label: "Runs per image", value: `${n(passesOf(c))}` },
      ];
    },
    now: "The field has moved from U-Nets (SD 1.5, SDXL) to transformers (SD3, FLUX and most video models), because transformers keep improving as they are scaled up and share tooling with LLMs.",
    compute: [
      {
        id: "i-den-c1",
        kind: "systems",
        q: () => "A diffusion transformer uses a VAE that downsamples by 8 and a patch size of 2. How many image tokens does it process for a 1,024 × 1,024 image?",
        answer: () => ditTokens(latentShape(1024, 1024, 8, 16), 2),
        unit: "tokens",
        working: () => "1,024 ÷ 8 = 128 per side in the latent; 128 ÷ 2 = 64 patches per side; 64 × 64",
      },
      {
        id: "i-den-c2",
        kind: "systems",
        q: () => "The same model goes from 512 × 512 to 1,024 × 1,024. By what factor does the number of token pairs in self-attention grow?",
        answer: () => (ditTokens(latentShape(1024, 1024, 8, 16), 2) / ditTokens(latentShape(512, 512, 8, 16), 2)) ** 2,
        unit: "×",
        working: () => "Tokens grow 4× (1,024 → 4,096). Pairs grow with the square: 4² = 16",
      },
    ],
    questions: [
      {
        id: "i-den-1",
        kind: "concepts",
        q: "Describe a U-Net and a diffusion transformer. Why did the field move to transformers?",
        a: "A U-Net is convolutional: it downsamples, processes, upsamples, with skip connections, and has attention at low resolutions. A diffusion transformer cuts the latent into patches and runs plain transformer blocks over the tokens. Transformers scale more predictably with size and data, handle text and image tokens uniformly, and reuse the optimizations built for LLMs.",
      },
      {
        id: "i-den-2",
        kind: "theory",
        q: "How is conditioning injected into the denoiser?",
        a: "Text through attention: in cross-attention the image features are the queries and the text embeddings supply keys and values; in joint-attention transformers text and image tokens share one sequence. The timestep, and often a pooled text vector, modulate normalization layers with a scale and shift (adaptive norm) or are simply added to the features.",
      },
      {
        id: "i-den-3",
        kind: "systems",
        q: "How does resolution affect the cost of a diffusion transformer?",
        a: "Tokens are proportional to pixel count. The linear parts of each block scale with tokens, and self-attention with tokens squared. Doubling the side length gives 4× the tokens, 4× the MLP work and 16× the attention pairs. High-resolution and video generation are dominated by attention.",
      },
      {
        id: "i-den-4",
        kind: "systems",
        q: "Is there an equivalent of the KV cache in diffusion?",
        a: "Not directly. An LLM's cache works because earlier tokens never change. In diffusion the whole latent changes at every step, so every token is recomputed. What can be reused: the text embeddings, computed once; and, approximately, intermediate features between neighbouring steps, because they change slowly. Feature-caching methods skip blocks on that basis.",
      },
    ],
  },
  {
    id: "cfg",
    name: "Guidance (CFG)",
    role: "Makes the image follow the prompt more strongly, by comparing a prediction made with the prompt against one made without it.",
    shape: (c) => (c.twoPass ? `2 passes · s = ${c.scale}` : "1 pass per step"),
    how: (c) => [
      "Classifier-free guidance runs the denoiser twice per step: once with the prompt and once with an empty prompt. The difference between the two predictions is the direction “more like the prompt”.",
      "The final prediction goes further in that direction than the prompted one alone: uncond + scale × (cond − uncond). Scale 1 is the plain prompted prediction; common values are 3 to 8.",
      c.twoPass
        ? `Here that means 2 passes at each of ${c.steps} steps. During training the prompt is dropped for about one example in ten, so one network learns both predictions.`
        : "This model is guidance-distilled: it was trained to produce the guided result in a single pass, with the scale given as an input. That halves the denoiser work.",
    ],
    facts: (c) => [
      { label: "Passes per step", value: c.twoPass ? "2 (with and without the prompt)" : "1 (guidance-distilled)" },
      { label: "Denoiser passes per image", value: `${c.steps} × ${c.twoPass ? 2 : 1} = ${n(passesOf(c))}` },
      { label: "Example at this scale", value: `uncond 0.2, cond 0.5 → ${cfgCombine([0.2], [0.5], c.scale)[0]!.toFixed(2)}` },
    ],
    now: "FLUX.1-dev takes the guidance scale as an input and needs one pass. Few-step distilled models usually run with guidance off entirely. A negative prompt is the same mechanism with the empty prompt swapped for a description of what to avoid.",
    mini: () => <DenoiseToy start={{ prompt: 0, scale: 3, steps: 20 }} />,
    compute: [
      {
        id: "i-cfg-c1",
        kind: "theory",
        q: () => "At one position, the unconditional prediction is 0.2 and the conditional prediction is 0.5. With guidance scale 7.5, what value does the sampler use?",
        answer: () => cfgCombine([0.2], [0.5], 7.5)[0]!,
        unit: "",
        working: () => "0.2 + 7.5 × (0.5 − 0.2)",
      },
      {
        id: "i-cfg-c2",
        kind: "systems",
        q: (c) => `An image is generated with ${c.steps} sampler steps${c.twoPass ? " and classifier-free guidance" : ", using a guidance-distilled model (one pass per step)"}. How many forward passes of the denoiser is that?`,
        answer: (c) => passesOf(c),
        unit: "passes",
        working: (c) => `${c.steps} steps × ${c.twoPass ? 2 : 1}`,
      },
    ],
    questions: [
      {
        id: "i-cfg-1",
        kind: "concepts",
        q: "What is classifier-free guidance, and why is it used?",
        a: "Without it, samples follow the prompt only loosely. CFG computes the prediction with and without the prompt, and extrapolates past the prompted one in the direction that separates them. Images match the prompt better and look sharper, at the price of less variety and twice the denoiser work.",
      },
      {
        id: "i-cfg-2",
        kind: "theory",
        q: "Where does the formula come from? Relate it to classifier guidance.",
        a: "By Bayes' rule, the gradient of log p(c | x) equals the gradient of log p(x | c) minus that of log p(x). Classifier guidance gets the left side from a separate classifier trained on noisy images. CFG gets the right side from one network trained with the prompt randomly dropped. Scaling that term by s samples from p(x)·p(c | x)^s: the prompt's influence is sharpened.",
      },
      {
        id: "i-cfg-3",
        kind: "concepts",
        q: "What goes wrong when the guidance scale is too high?",
        a: "Colours over-saturate, contrast is exaggerated, fine detail turns into artefacts, and different seeds give near-identical images. The extrapolated prediction is pushed outside the range of values the model saw in training. The toy on this page shows the same thing: points overshoot the target.",
      },
      {
        id: "i-cfg-4",
        kind: "systems",
        q: "CFG doubles the work. How can that be reduced?",
        a: "Batch the two passes together, which helps throughput but not total compute. Apply guidance only during part of the schedule. Use a guidance-distilled model that takes the scale as an input and runs once. Or use a few-step distilled model that needs no guidance.",
      },
      {
        id: "i-cfg-5",
        kind: "concepts",
        q: "What is a negative prompt, mechanically?",
        a: "In CFG's formula, the “without the prompt” prediction is computed with the negative prompt instead of an empty one. Guidance then pushes toward the prompt and away from whatever the negative prompt describes.",
      },
    ],
  },
  {
    id: "step",
    name: "Sampler step",
    role: "Uses the prediction to move the latent a little way toward a clean image. Then the loop repeats with the result.",
    shape: (c) => `${c.steps} update${c.steps === 1 ? "" : "s"}`,
    how: (c) => [
      "The denoiser's output says which way “less noisy” is. The sampler decides how far to move. The simplest rule is an Euler step: latent ← latent − step size × predicted velocity.",
      "Deterministic samplers (DDIM, Euler, DPM-Solver) solve an ordinary differential equation: the same noise always gives the same image. Stochastic samplers add a little fresh noise at each step.",
      `After ${c.steps} steps the latent is clean. Because every step is an approximation, fewer steps means larger error, unless the path is straight or the model was trained to take large steps.`,
    ],
    facts: (c) => [
      { label: "Steps", value: `${c.steps}, each of size ${(1 / c.steps).toFixed(3)} on a uniform grid` },
      { label: "Denoiser passes", value: `${n(passesOf(c))}` },
    ],
    now: "Distillation has cut steps from tens to a handful: consistency models (LCM), adversarial distillation (SDXL Turbo) and FLUX.1-schnell run in 1 to 4 steps.",
    mini: () => <DenoiseToy start={{ prompt: -1, scale: 1, steps: 3 }} />,
    link: { href: "#/diffusion-sampler", label: "Open the diffusion sampler visualizer" },
    questions: [
      {
        id: "i-stp-1",
        kind: "theory",
        q: "What is the difference between DDPM and DDIM sampling?",
        a: "DDPM samples the reverse chain as trained: each step adds noise, and it needs many steps. DDIM uses the same trained network but a deterministic update: estimate the clean image, then move to the next noise level without adding noise. It works in 20 to 50 steps, and because it is deterministic it can be run backwards to turn an image into its noise.",
      },
      {
        id: "i-stp-2",
        kind: "concepts",
        q: "Deterministic or stochastic sampler: what is the practical difference?",
        a: "Deterministic samplers are reproducible, converge in fewer steps, and change smoothly as the step count changes. Stochastic samplers inject noise that can correct earlier errors, sometimes giving better detail with many steps, but results change with the step count and they need more steps.",
      },
      {
        id: "i-stp-3",
        kind: "systems",
        q: "How do few-step models reach 1 to 4 steps?",
        a: "By distillation: a student is trained to reproduce in one jump what the teacher does in many. Variants are progressive distillation, consistency distillation, and adversarial distillation, which adds a discriminator. The usual costs are some loss of variety and fine detail, and guidance being fixed at training time.",
      },
      {
        id: "i-stp-4",
        kind: "theory",
        q: "Why do straighter paths need fewer steps?",
        a: "An Euler step follows the current direction in a straight line, so its error comes from the path curving during the step. If the path from noise to image is exactly straight, one step is exact. Rectified flow trains toward straight paths, and “reflow” straightens them further.",
        follow: ["See it in the toy on this page: with a prompt at scale 1 there is a single target, the path is straight, and 1 step already puts every point on the blob's centre."],
      },
    ],
  },
  {
    id: "vae",
    name: "VAE decoder",
    role: "Turns the finished latent back into pixels. Its encoder is what defined the latent space the whole process runs in.",
    shape: (c) => `3 × ${n(c.size)} × ${n(c.size)}`,
    how: (c) => {
      const z = latentOf(c);
      return [
        `A variational autoencoder is trained separately, before the diffusion model. Its encoder compresses each ${model(c).vaeFactor} × ${model(c).vaeFactor} block of pixels into ${z.channels} numbers; its decoder reverses that.`,
        `Diffusion then happens entirely in that compressed space: ${n(z.values)} values instead of ${n(3 * c.size * c.size)}. This is what “latent diffusion” means, and it is why generation is affordable.`,
        "The decoder runs once, at the end. It cannot restore detail the latent does not carry, so the VAE sets a ceiling on fine detail such as small text and faces.",
      ];
    },
    facts: (c) => {
      const z = latentOf(c);
      return [
        { label: "In", value: dims(z) },
        { label: "Out", value: `3 × ${n(c.size)} × ${n(c.size)}` },
        { label: "Compression", value: `${compressionRatio(c.size, c.size, z)}×` },
        { label: "Runs", value: "once per image" },
      ];
    },
    now: "SD3 and FLUX moved from 4 to 16 latent channels: less compression, better fine detail, and a harder job for the denoiser. Video models use VAEs that also compress along time.",
    questions: [
      {
        id: "i-vae-1",
        kind: "concepts",
        q: "Why run diffusion in a latent space rather than on pixels?",
        a: "Most of an image's pixels carry detail that a good autoencoder can restore. Working on a latent with dozens of times fewer values makes every denoising step far cheaper, and lets the denoiser spend its capacity on composition and content rather than on pixel-level texture.",
      },
      {
        id: "i-vae-2",
        kind: "theory",
        q: "What limits quality in the VAE, and why move to 16 channels?",
        a: "It is a bottleneck: anything not encoded in the latent cannot be generated, however good the denoiser is. Four channels lose small text and fine facial detail. Sixteen channels reconstruct much better, but the latent distribution is harder to model, so the denoiser needs more capacity.",
      },
      {
        id: "i-vae-3",
        kind: "systems",
        q: "The decoder runs once, yet it is often what runs out of memory at high resolution. Why?",
        a: "Its last layers work at full pixel resolution with many feature channels, so activation memory scales with pixel count. The fix is to decode in tiles or slices and blend the seams, trading some time for memory.",
      },
      {
        id: "i-vae-4",
        kind: "concepts",
        q: "Why is the latent multiplied by a scaling factor (0.18215 in SD 1.5)?",
        a: "The raw encoder output does not have unit variance. The noise schedule assumes data and noise are on a comparable scale, so latents are rescaled to roughly unit variance before diffusion and divided back before decoding.",
      },
    ],
  },
  {
    id: "train",
    name: "Training objective",
    role: "How the denoiser was taught: noise a real image by a known amount, and ask the network what was added.",
    shape: (c) => model(c).objective,
    how: (c) => [
      "Take an image and its caption. Encode the image to a latent x₀. Pick a random noise level t and a random noise sample ε, and mix them into x_t.",
      isFlow(c) ? "The network sees x_t, t and the caption, and is trained with a squared-error loss to output the velocity ε − x₀." : "The network sees x_t, t and the caption, and is trained with a squared-error loss to output the noise ε.",
      "Each training example needs a single forward pass: there is no need to run the whole chain. The caption is replaced by an empty one about 10% of the time, which is what makes classifier-free guidance possible later.",
    ],
    facts: (c) => [
      { label: "Target", value: isFlow(c) ? "velocity, ε − x₀" : "noise, ε" },
      { label: "Loss", value: "mean squared error, weighted by noise level" },
      { label: "Frozen during training", value: "VAE and text encoders" },
    ],
    now: "Fine-tuning is mostly done with LoRA adapters: small low-rank updates that train in minutes to hours and ship as files of a few megabytes. Spatial control comes from add-on networks such as ControlNet.",
    link: { href: "#/diffusion-training", label: "Open the diffusion training visualizer" },
    questions: [
      {
        id: "i-trn-1",
        kind: "theory",
        q: "Write the training loop of a latent diffusion model.",
        a: "Sample an image and caption. Encode the image with the frozen VAE to x₀. Sample t and ε, form x_t = α_t·x₀ + σ_t·ε. With some probability drop the caption. Predict with the network from (x_t, t, caption), take the squared error against the target (ε, or ε − x₀ for flow matching), and step the optimizer.",
      },
      {
        id: "i-trn-2",
        kind: "theory",
        q: "How does predicting noise relate to the score function?",
        a: "The score is the gradient of the log-density of the noised data. For Gaussian noising it equals −ε ÷ σ_t in expectation, so a network that predicts the noise is estimating the score, up to a scale. Sampling follows the score from noise toward high-density regions, which are images.",
      },
      {
        id: "i-trn-3",
        kind: "concepts",
        q: "Compare diffusion, GANs and autoregressive image models.",
        a: "A GAN generates in one pass and is fast, but training is unstable and it tends to miss parts of the distribution. Diffusion trains with a stable regression loss and covers the distribution well, but sampling takes many passes. Autoregressive models predict image tokens one after another with a transformer, which fits naturally inside a multimodal LLM but needs a pass per token.",
      },
      {
        id: "i-trn-4",
        kind: "systems",
        q: "What is LoRA, and why is it so common for image models?",
        a: "Instead of updating a weight matrix W, train two small matrices B and A and use W + B·A. Under 1% of the parameters are trained, the result is a small file, several can be combined, and it can be merged into W so inference costs nothing extra.",
      },
      {
        id: "i-trn-5",
        kind: "concepts",
        q: "How does ControlNet add control from an edge map or a pose?",
        a: "A trainable copy of part of the denoiser takes the control image as extra input and produces residuals that are added into the frozen original. The base model is untouched, so one base can be paired with many controls.",
      },
    ],
  },
  {
    id: "cost",
    name: "Inference cost",
    role: "Where the time and memory go for one image, and which settings move them.",
    shape: (c) => `${n(passesOf(c))} denoiser passes`,
    how: (c) => [
      `Time for one image ≈ text encoding (once) + ${c.steps} steps × ${c.twoPass ? 2 : 1} pass${c.twoPass ? "es" : ""} × one denoiser pass + VAE decode (once). The denoiser term dominates.`,
      "Unlike an LLM, the amount of work is known before starting: it does not depend on the content, and nothing grows during the request.",
      "The levers, largest first: fewer steps (better sampler or a distilled model), dropping the second guidance pass, lower resolution, then precision and compilation.",
    ],
    facts: (c) => {
      const tokens = tokensOf(c);
      return [
        { label: "Denoiser passes", value: `${c.steps} × ${c.twoPass ? 2 : 1} = ${n(passesOf(c))}` },
        { label: "Other passes", value: "text encoders once, VAE decoder once" },
        ...(tokens ? [{ label: "Tokens per pass", value: n(tokens) }] : [{ label: "Latent per pass", value: dims(latentOf(c)) }]),
        { label: "Compared with 4 steps, no CFG", value: `${(passesOf(c) / 4).toFixed(1)}× the denoiser work` },
      ];
    },
    now: "Interactive products run distilled few-step models. Feature caching between steps, compiled graphs and quantized transformers are the common engine-level gains. Video multiplies the token count by the number of latent frames.",
    questions: [
      {
        id: "i-cst-1",
        kind: "systems",
        q: "Break down the latency of generating one image.",
        a: "Text encoding once, small. Then the loop: steps times passes per step times the cost of one denoiser pass; this is nearly all of it. Then one VAE decode, noticeable at high resolution. Add queueing, and model loading if components are swapped in and out of GPU memory.",
      },
      {
        id: "i-cst-2",
        kind: "systems",
        q: "You have to halve the latency of an image endpoint. What are the options?",
        a: "Halve the steps with a better sampler and check quality. Remove the second guidance pass with a guidance-distilled model. Move to a few-step distilled model for a much larger gain at some cost in variety. Lower the resolution and upscale. Then half precision, compilation and feature caching. Each needs a side-by-side quality check.",
      },
      {
        id: "i-cst-3",
        kind: "systems",
        q: "How does serving a diffusion model differ from serving an LLM?",
        a: "An LLM request has unknown output length, streams tokens, and holds a KV cache that grows, so the engine schedules at every step and memory is the constraint. A diffusion request is a fixed amount of work known in advance, with no growing state; it is compute-bound, batches cleanly with others of the same resolution and step count, and has predictable latency.",
      },
      {
        id: "i-cst-4",
        kind: "concepts",
        q: "How does video generation extend this pipeline?",
        a: "The latent gains a time axis, and the VAE compresses time as well as space. The denoiser attends across space and time, so the token count is frames × height × width in latent patches. Everything else is the same loop. Cost is dominated by attention over a very long sequence.",
      },
    ],
  },
];

/* ── Diagram ───────────────────────────────────────────────────────── */

const RAIL = 250;

const layout: MapLayout = {
  width: 1300,
  height: 420,
  frames: [{ x: 225, y: 60, w: 725, h: 282, label: "DENOISING LOOP" }],
  nodes: [
    { stage: "text-enc", x: 40, y: 80, w: 160, h: 60, title: "TEXT ENCODER" },
    { stage: "noise", x: 40, y: RAIL - 32, w: 160, h: 64, title: "START NOISE" },
    { stage: "schedule", x: 250, y: 150, w: 150, h: 46, title: "NOISE LEVEL" },
    { stage: "denoiser", x: 432, y: RAIL - 60, w: 180, h: 120, title: "DENOISER" },
    { stage: "cfg", x: 636, y: RAIL - 32, w: 140, h: 64, title: "GUIDANCE" },
    { stage: "step", x: 800, y: RAIL - 32, w: 128, h: 64, title: "SAMPLER" },
    { stage: "vae", x: 976, y: RAIL - 32, w: 150, h: 64, title: "VAE DECODER" },
    { stage: "cost", x: 976, y: 80, w: 284, h: 30, title: "INFERENCE COST", pill: true },
    { stage: "train", x: 40, y: 366, w: 372, h: 30, title: "TRAINING OBJECTIVE", pill: true },
  ],
  wires: [
    { pts: [[200, RAIL], [432, RAIL]] },
    // prompt embeddings into the top of the denoiser
    { pts: [[200, 110], [522, 110], [522, RAIL - 60]] },
    // noise level into the denoiser
    { pts: [[400, 173], [416, 173], [416, 215], [432, 215]] },
    { pts: [[612, RAIL], [636, RAIL]] },
    { pts: [[776, RAIL], [800, RAIL]] },
    { pts: [[928, RAIL], [976, RAIL]] },
    { pts: [[1126, RAIL], [1170, RAIL]] },
    // the loop: the updated latent goes round again
    { pts: [[864, RAIL + 32], [864, 320], [404, 320], [404, RAIL]], dashed: true },
  ],
  joins: [],
  labels: [
    { x: 40, y: 68, text: "PROMPT" },
    { x: 40, y: RAIL - 44, text: "SEED" },
    { x: 1182, y: RAIL + 4, text: "IMAGE" },
    { x: 532, y: 104, text: "TEXT, EVERY STEP" },
    { x: 738, y: 313, text: "UPDATED LATENT GOES ROUND AGAIN", anchor: "middle" },
  ],
};

const TO_DENOISER: readonly Point[] = [[522, 110], [522, RAIL - 40]];
const LEVEL: readonly Point[] = [[325, 173], [416, 173], [416, 215], [450, 215]];
const journey: readonly JourneyLeg<ImageCtx>[] = [
  { seconds: 1.8, path: [[40, RAIL], [200, RAIL]], also: [[[40, 110], [200, 110]]], chip: () => "noise", say: () => "The prompt becomes a list of vectors. The seed becomes pure noise." },
  { seconds: 2.4, path: [[200, RAIL], [440, RAIL]], also: [[[200, 110], [522, 110], [522, RAIL - 40]], LEVEL], chip: () => "noise", say: () => "Three things reach the denoiser: the noise, the text, and how noisy it is right now." },
  { seconds: 1.8, path: [[440, RAIL], [612, RAIL]], chip: () => "step 1", say: (c) => (c.twoPass ? "The denoiser guesses the noise twice: with the prompt, and without it." : "The denoiser guesses, once, which way leads to a clean image.") },
  { seconds: 1.4, path: [[612, RAIL], [776, RAIL]], chip: () => "step 1", say: (c) => (c.twoPass ? "Guidance pushes the guess further toward the prompt." : "No second guess to combine here: this pipeline runs one pass per step.") },
  { seconds: 1.4, path: [[776, RAIL], [864, RAIL]], chip: () => "step 1", say: () => "The sampler takes one step from noise toward an image." },
  { seconds: 2, path: [[864, RAIL], [864, 320], [404, 320], [404, RAIL]], chip: () => "step 2", say: () => "The slightly cleaner latent goes round again." },
  { seconds: 3, path: [[404, RAIL], [864, RAIL]], also: [TO_DENOISER, LEVEL], chip: (c, f) => `step ${Math.min(c.steps, 2 + Math.floor(f * Math.max(1, c.steps - 1)))}`, say: (c) => `The same loop, ${c.steps} steps in all, with less noise each time.` },
  { seconds: 2, path: [[864, RAIL], [1126, RAIL]], chip: () => "latent", say: () => "The finished latent leaves the loop. The VAE decoder turns it into pixels." },
  { seconds: 0.9, path: [[1126, RAIL], [1170, RAIL]], chip: () => "image", say: () => "The image is ready." },
];

export const IMAGE_TRACK: Track<ImageCtx> = { id: "image", name: "Image generation", stages, layout, journey };

export const IMAGE_ORDER = ["text-enc", "noise", "schedule", "denoiser", "cfg", "step", "vae", "train", "cost"];
