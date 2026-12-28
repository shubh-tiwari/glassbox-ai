import { tokensForPicture } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const page = tokensForPicture(1120, 1568, 14, 2);

export const VISION_LANGUAGE_STAGE: Omit<AgentStage, "id"> & { readonly id: "vision-language" } = {
  id: "vision-language",
  name: "Vision-language models",
  questions: [
    {
      id: "vl-1",
      kind: "concepts",
      q: "How does a picture get into a model that was made for text?",
      a: "It is cut into patches of, say, 14 × 14 pixels. Each patch goes through one matrix and becomes a vector. A picture encoder lets the patches look at each other, so that each vector knows about its surroundings. Then a small network, the projector, turns these vectors into the size and the kind of vector that the text model expects. They are put into the row of tokens where the picture belongs. From there on, the text model treats them like words.",
      follow: ["What is trained if you add pictures to a finished text model? (Often first only the projector, with both large models frozen, and then more of it.)"],
    },
    {
      id: "vl-2",
      kind: "concepts",
      q: "Your model describes photos well, but gets numbers on scanned invoices wrong. Why, and what do you do?",
      a: "The page was probably shrunk until a digit was only a few pixels high, or a digit shares a token with too much else. What is lost there cannot come back, and the model then writes a number that looks likely. Send a larger picture, cut it into tiles, or first find the table and crop to it. Test it with pages where you know the numbers, and rising font sizes. For sums and account numbers, add checks: does the total match the items?",
      follow: ["Why is this mistake hard to notice? (The answer looks just as sure and as tidy as a right one.)"],
    },
    {
      id: "vl-3",
      kind: "theory",
      q: "Why do many models merge 2 × 2 patches, and what is the difference between averaging and pixel shuffle?",
      a: "The text model is the expensive part, and a quarter of the tokens makes it much cheaper. Averaging adds up the four vectors, so it no longer shows which part came from where. Pixel shuffle puts the four vectors one after the other, and a matrix brings them to the text model's width. If that is wide enough, nothing needs to be lost. That is why small patches with a merge often beat large patches: the encoder still works on fine details.",
      follow: ["When does pixel shuffle lose something as well? (When the four vectors together are wider than what the text model takes.)"],
    },
    {
      id: "vl-4",
      kind: "systems",
      q: "Why are large pictures cut into tiles, and what goes wrong at the borders?",
      a: "In the encoder every patch looks at every other, so twice the side means 16 times the work. Many encoders were also trained for one fixed size. Tiles keep each piece at that size, and they can be worked on at the same time. But something that lies across a border is seen in halves. A small copy of the whole picture gives the overview, and tokens that mark where each row of tiles ends help the text model to put the pieces in order. Some newer encoders take any size and use windows inside instead.",
      follow: ["What else could help at the borders? (Tiles that overlap a little, for a few more tokens.)"],
    },
    {
      id: "vl-5",
      kind: "systems",
      q: "Users of your chat send many screenshots, and the costs explode. Where do you look?",
      a: "Count tokens by kind first. A picture stays in the chat, so its tokens are read again with every message. Prefix caching helps a lot, as long as the picture stays in the same place, byte for byte. Then choose the size by the task: a small version for a first look, the full one only when details are asked for. Later in the chat, replace old pictures by a short description, and keep a way to load them again. Encode the same picture only once and store the result.",
      follow: ["What do you lose with the description? (Everything that nobody thought of writing down.)"],
    },
  ],
  compute: [
    { id: "vl-c1", kind: "concepts", q: "A scanned page of 1,120 × 1,568 pixels is cut into patches of 14 × 14, and 2 × 2 of them become one token. How many tokens is that?", answer: page, unit: "tokens", tolerance: 0.01, working: "One token covers 28 × 28 pixels. 1,120 ÷ 28 = 40 and 1,568 ÷ 28 = 56, so 40 × 56 = 2,240." },
    { id: "vl-c2", kind: "systems", q: "A picture has 2,304 patches, and each looks at all of them. Now it is cut into 4 equal tiles that are encoded one by one, plus a small copy with as many patches as one tile. What percentage of the pairs is left?", answer: (5 / 16) * 100, unit: "%", tolerance: 0.02, working: "2,304² = 5,308,416 pairs. Five views with 576 patches: 5 × 576² = 1,658,880. That is 5 ÷ 16 = 31.25%." },
  ],
};
