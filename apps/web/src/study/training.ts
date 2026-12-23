import { ADAM_FP32_BYTES, GiB, MODEL_PRESETS, loraForModel } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

type TrainingStage = Omit<AgentStage, "id"> & { readonly id: "next-token-trainer" | "lora" };

const lora7b = loraForModel(MODEL_PRESETS["llama2-7b"], 16, ["q", "v"]).trainable;
const full8b = (loraForModel(MODEL_PRESETS["llama3-8b"], 8, ["q"]).total * ADAM_FP32_BYTES) / GiB;

export const TRAINING_STAGES: readonly TrainingStage[] = [
  {
    id: "next-token-trainer",
    name: "Next-token trainer",
    questions: [
      {
        id: "tr-1",
        kind: "concepts",
        q: "What does a language model learn from, and why is no labelling needed?",
        a: "It predicts each next token in ordinary text, and the text itself supplies the right answer. This is called self-supervised learning. One sequence of T tokens gives T − 1 predictions, all trained in parallel because the causal mask hides the future from each position.",
        follow: ["What is teacher forcing, and how does it differ from generation?"],
      },
      {
        id: "tr-2",
        kind: "theory",
        q: "Why cross-entropy, and what is its gradient with respect to the logits?",
        a: "Minimising −ln p(correct token) is maximum likelihood, and equals minimising the KL divergence from the data distribution up to a constant. Through a softmax, the gradient is simply predicted probability minus target: p − y. It is large when the model is confidently wrong and vanishes when it is right.",
        follow: ["Derive it for two classes."],
      },
      {
        id: "tr-3",
        kind: "concepts",
        q: "Your first training step reports a loss of 25 with a 32,000-token vocabulary. Is something wrong?",
        a: "Yes. A model that guesses evenly has loss ln(32,000) ≈ 10.4. A much higher start means it is confidently wrong before learning anything, usually because the output layer is initialised too large or the labels are misaligned by a position. Checking the first loss is a cheap test.",
      },
      {
        id: "tr-4",
        kind: "concepts",
        q: "Training loss is falling but validation loss is rising. What do you do?",
        a: "The model is overfitting: learning details of the training text that do not generalise. Get more or more varied data, stop at the best validation checkpoint, add regularisation such as weight decay or dropout, or use a smaller model. Check first that the validation set is drawn from the same kind of data.",
        follow: ["Why is this rarer in large-scale pretraining than in fine-tuning?"],
      },
      {
        id: "tr-5",
        kind: "systems",
        q: "The loss suddenly spikes in the middle of a run. What are the likely causes?",
        a: "A learning rate that is too high, a bad batch, or numeric overflow in low precision. Look at the gradient norm just before the spike. The usual defences are gradient clipping, warm-up followed by decay, skipping steps with non-finite gradients, and frequent checkpoints so you can roll back.",
      },
    ],
    compute: [
      { id: "tr-c1", kind: "theory", q: "A model has a vocabulary of 50,000 tokens and is untrained, so it guesses evenly. What is its cross-entropy loss, in nats?", answer: Math.log(50_000), unit: "nats", tolerance: 0.02, working: `ln(50,000) = ${Math.log(50_000).toFixed(2)}.` },
      { id: "tr-c2", kind: "theory", q: "A model's loss is 2.0 nats per token. What is its perplexity?", answer: Math.exp(2), unit: "", tolerance: 0.02, working: `Perplexity = e^loss = e² = ${Math.exp(2).toFixed(2)}: like choosing among about seven equally likely tokens.` },
    ],
  },
  {
    id: "lora",
    name: "LoRA",
    questions: [
      {
        id: "lo-1",
        kind: "concepts",
        q: "Explain LoRA in thirty seconds.",
        a: "Freeze the pretrained weights and learn the change to them as a product of two thin matrices, B·A, of rank r. That is r(d_in + d_out) numbers instead of d_in × d_out, often well under 1% of the model. Gradients and optimizer state shrink by the same factor. After training the change can be merged into the weights, so inference costs nothing extra.",
        follow: ["Why might the needed change be low rank?"],
      },
      {
        id: "lo-2",
        kind: "theory",
        q: "Why is B initialised to zero and A randomly? What if both were zero?",
        a: "With B = 0 the product is zero, so training starts from exactly the pretrained model. The gradient for B depends on A, and the gradient for A depends on B. If both were zero, both gradients would be zero and nothing would ever move. A being random breaks that.",
        follow: ["What does alpha / r do when you change the rank?"],
      },
      {
        id: "lo-3",
        kind: "systems",
        q: "Where does the memory saving of LoRA come from?",
        a: "Not from the frozen weights, which are still loaded. It comes from gradients and optimizer state, which are needed only for trainable parameters. With Adam in FP32 a trainable parameter costs about 16 bytes. Activations stay, so long sequences still need memory. QLoRA goes further by holding the frozen weights in 4 bits.",
      },
      {
        id: "lo-4",
        kind: "systems",
        q: "You need to serve 200 customers, each with their own fine-tuned model. How?",
        a: "Keep one copy of the base model and 200 small adapters. Load adapters on demand and apply each request's own adapter at run time, so requests for different customers can share a batch. Merging would be slightly faster per request but needs a full copy of the weights per customer.",
        follow: ["When would you merge anyway?"],
      },
      {
        id: "lo-5",
        kind: "concepts",
        q: "When would you not use LoRA?",
        a: "When the change is large: a new language, a very different domain, or continued pretraining. Full fine-tuning can then do better. And when the problem is missing facts that change often, retrieval is usually the better tool. Try a good prompt first, since it costs nothing to undo.",
      },
    ],
    compute: [
      { id: "lo-c1", kind: "systems", q: "A model has 32 layers and hidden size 4,096. Its query and value projections are both 4,096 × 4,096. How many trainable parameters does LoRA add at rank 16 on those two?", answer: lora7b, unit: "parameters", tolerance: 0.02, working: `32 × 2 × 16 × (4,096 + 4,096) = ${lora7b.toLocaleString("en-US")}.` },
      { id: "lo-c2", kind: "systems", q: "Fully fine-tuning 8.03 billion parameters in FP32 with Adam needs 16 bytes per parameter (weight, gradient, two averages). How many GiB is that, before activations?", answer: full8b, unit: "GiB", tolerance: 0.02, working: `8.03 × 10⁹ × 16 ÷ 2³⁰ ≈ ${full8b.toFixed(0)} GiB.` },
    ],
  },
];

export const trainingStage = (id: TrainingStage["id"]): TrainingStage => TRAINING_STAGES.find((stage) => stage.id === id)!;
