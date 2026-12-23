/** Sizes and pass counts of a latent diffusion pipeline. Pure arithmetic; no model is run. */

export interface LatentShape {
  readonly channels: number;
  readonly height: number;
  readonly width: number;
  /** channels × height × width */
  readonly values: number;
}

const positiveInt = (name: string, value: number) => {
  if (!Number.isInteger(value) || value <= 0) throw new RangeError(`${name} must be a positive integer (got ${value})`);
};

/** Latent grid for an image: each side divided by the VAE's downsampling factor. */
export function latentShape(imageWidth: number, imageHeight: number, vaeFactor: number, channels: number): LatentShape {
  for (const [n, v] of Object.entries({ imageWidth, imageHeight, vaeFactor, channels })) positiveInt(n, v);
  if (imageWidth % vaeFactor !== 0 || imageHeight % vaeFactor !== 0) {
    throw new RangeError(`image ${imageWidth}×${imageHeight} is not divisible by the VAE factor ${vaeFactor}`);
  }
  const width = imageWidth / vaeFactor;
  const height = imageHeight / vaeFactor;
  return { channels, height, width, values: channels * height * width };
}

/** RGB pixel values per latent value: how much smaller the denoiser's input is than the image. */
export function compressionRatio(imageWidth: number, imageHeight: number, latent: LatentShape): number {
  return (3 * imageWidth * imageHeight) / latent.values;
}

/** Tokens a diffusion transformer sees: the latent cut into patch × patch squares. */
export function ditTokens(latent: LatentShape, patch: number): number {
  positiveInt("patch", patch);
  if (latent.width % patch !== 0 || latent.height % patch !== 0) {
    throw new RangeError(`latent ${latent.width}×${latent.height} is not divisible by patch size ${patch}`);
  }
  return (latent.width / patch) * (latent.height / patch);
}

/**
 * Denoiser forward passes for one image.
 * Classifier-free guidance evaluates the network twice per step (with and without the prompt).
 */
export function denoiserPasses(steps: number, classifierFreeGuidance: boolean): number {
  positiveInt("steps", steps);
  return steps * (classifierFreeGuidance ? 2 : 1);
}

/** Classifier-free guidance: ε = ε_uncond + scale × (ε_cond − ε_uncond), element-wise. */
export function cfgCombine(uncond: readonly number[], cond: readonly number[], scale: number): number[] {
  if (uncond.length !== cond.length) throw new RangeError(`predictions differ in length (${uncond.length} vs ${cond.length})`);
  return uncond.map((u, i) => u + scale * (cond[i]! - u));
}
