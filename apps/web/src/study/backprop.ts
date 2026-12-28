import { countWeights, createNetwork } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const small = countWeights(createNetwork({ depth: 3, activation: "relu", scale: 1, skip: false }, 1));

export const BACKPROP_STAGE: Omit<AgentStage, "id"> & { readonly id: "backpropagation" } = {
  id: "backpropagation",
  name: "Backpropagation",
  questions: [
    {
      id: "bp-1",
      kind: "concepts",
      q: "Explain backpropagation without formulas.",
      a: "Run the network and keep every value on the way. Compare the output with the right answer. Then go through the layers in reverse: each layer turns the error at its output into an error at its input, and works out from it how each of its weights should change. Every layer reuses what the next one found, so one trip back gives the gradient of every weight.",
      follow: ["What is the difference between backpropagation and gradient descent? (One computes the gradient, the other uses it.)"],
    },
    {
      id: "bp-2",
      kind: "theory",
      q: "Derive the gradients of a layer z = Wh + b, h' = f(z).",
      a: "Let g be the gradient of the loss with respect to h'. Then δ = g ⊙ f'(z) is the gradient with respect to z. From it: ∂L/∂W = δhᵀ, ∂L/∂b = δ, and ∂L/∂h = Wᵀδ, which is the g of the layer before. The shapes are a good check: each gradient has the shape of the thing it belongs to.",
      follow: ["What changes for a batch of examples?", "What changes with a skip connection? (∂L/∂h = Wᵀδ + g.)"],
    },
    {
      id: "bp-3",
      kind: "theory",
      q: "Why go backward? The chain rule also works from input to output.",
      a: "It gives the same answer at a very different cost. Forward mode carries the effect of one input through the network, so it needs a pass per weight. Reverse mode carries the effect on one output back, so it needs a pass per output. Training has billions of weights and a single loss, so reverse mode wins by a factor of billions. The price is memory: the values of the forward pass must be kept.",
      follow: ["When is forward mode the better choice? (Few inputs, many outputs.)"],
    },
    {
      id: "bp-4",
      kind: "concepts",
      q: "What causes vanishing and exploding gradients, and what helps?",
      a: "Going back, the error is multiplied at each layer by the weights and the slope of the activation. If those factors are mostly below 1 the product shrinks exponentially with depth, and above 1 it grows. What helps: activations that do not saturate, starting weights scaled to the layer size, skip connections, normalisation, and clipping the gradient norm for the exploding case.",
      follow: ["Why is a sigmoid especially bad? (Its slope is at most ¼.)", "Why does clipping not help when gradients vanish?"],
    },
    {
      id: "bp-5",
      kind: "systems",
      q: "Training runs out of memory, but the same model serves requests without trouble. Why, and what can you do?",
      a: "Training keeps the values of every layer until the backward pass has used them, and also stores gradients and optimizer state. Options: a smaller batch with gradient accumulation, mixed precision, or gradient checkpointing, which keeps only some layers' values and computes the others again on the way back. Checkpointing costs roughly one extra forward pass and saves most of the activation memory.",
      follow: ["What do you lose with gradient accumulation? (Time per step; the gradient itself is the same, apart from layers such as batch norm.)"],
    },
  ],
  compute: [
    { id: "bp-c1", kind: "theory", q: "An error goes back through 10 sigmoid layers. Every weight is 1 and there is one unit per layer. At best, what fraction of it is left? Answer in millionths.", answer: 0.25 ** 10 * 1e6, unit: "millionths", tolerance: 0.05, working: `A sigmoid's slope is at most ¼, so ¼¹⁰ = 1 ÷ 1,048,576 ≈ ${(0.25 ** 10 * 1e6).toFixed(2)} millionths.` },
    { id: "bp-c2", kind: "theory", q: "A network has 2 inputs, 3 hidden layers of 4 units and 1 output, with a bias on every unit. How many runs would it take to find all gradients by nudging each weight and bias up and down?", answer: 2 * small, unit: "runs", tolerance: 0, working: `(2 + 1) × 4 + 2 × (4 + 1) × 4 + (4 + 1) = ${small} numbers, and two runs for each = ${2 * small}.` },
  ],
};
