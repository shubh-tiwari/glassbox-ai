import { chanceOfOne, triesFor } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const month = chanceOfOne(0.001, 20 * 30);

export const INJECTION_STAGE: Omit<AgentStage, "id"> & { readonly id: "prompt-injection" } = {
  id: "prompt-injection",
  name: "Prompt injection",
  questions: [
    {
      id: "inj-1",
      kind: "concepts",
      q: "What is prompt injection, and why has nobody fixed it for good?",
      a: "Text that an agent reads contains instructions, and the model follows them as if they came from the user. A database can keep commands and data apart with parameters. A language model has one input, and both arrive in it as tokens. Training and prompts make the model less likely to obey, but that is a habit, not a guarantee.",
      follow: ["What is the difference between direct and indirect injection? (The user types it, or it arrives in a page, file, email or tool result.)"],
    },
    {
      id: "inj-2",
      kind: "systems",
      q: "Design an email assistant that can read private files and send messages. How do you keep it safe?",
      a: "Assume the model will be fooled, and limit what that can do. Give each task only the tools and files it needs. Record where every value came from, and let code refuse to send private data to an address that came from outside text. Ask the user about the rare unclear cases, showing the exact message and address. Then close the side doors: links, images and code that can reach the network. Warnings and detectors go on top, as extra layers.",
      follow: ["The message goes to the right person but contains the wrong data. How do you catch that?", "How do you test it before launch?"],
    },
    {
      id: "inj-3",
      kind: "systems",
      q: "A vendor offers a detector that blocks 99% of injections. Do you buy it?",
      a: "Perhaps, but not as the main defence. The attacker can try again for free, and 100 tries at 1% succeed 63% of the time. The 99% was also measured on known attacks, while a real attacker adapts to the detector. Ask how many honest pages it blocks, since that costs users work. It is useful for noticing attacks and cutting noise, behind limits that hold when it fails.",
    },
    {
      id: "inj-4",
      kind: "concepts",
      q: "Which three things must come together for data to leak, and how do you use that?",
      a: "Access to private data, contact with untrusted text, and a way to send something out. Remove any one and an injection cannot steal data. So split the work: an agent that reads the web gets no private data, and one that holds private data cannot send freely. Remember that a way out can be small: a web search, a loaded image or a public comment all carry text out.",
      follow: ["What harm is still possible without a leak? (Deleting or changing things, wrong answers, spending money.)"],
    },
    {
      id: "inj-5",
      kind: "systems",
      q: "How would you keep the agent that decides away from the text it cannot trust?",
      a: "Use two models. One sees only the user's request and writes the plan: which tools to call, in which order. The other reads the untrusted text, has no tools, and returns values such as a date or a name. Code carries those values around with a label saying where they came from, and checks the label before each tool call. The price is flexibility: tasks where a page must decide the next step no longer fit.",
      follow: ["Can the returned value itself be harmful? (Yes, so fix its type and never let it choose a destination.)"],
    },
  ],
  compute: [
    { id: "inj-c1", kind: "systems", q: "Your defences stop 99.9% of attacks. An agent meets 20 attacks a day. What is the chance of at least one success in 30 days, in percent?", answer: month * 100, unit: "%", tolerance: 0.02, working: `20 × 30 = 600 attacks. 1 − 0.999⁶⁰⁰ = ${(month * 100).toFixed(1)}%.` },
    { id: "inj-c2", kind: "systems", q: "One attack works 2% of the time. How many tries does an attacker need for a 90% chance of at least one success?", answer: triesFor(0.02, 0.9), unit: "tries", tolerance: 0.01, working: `ln(1 − 0.9) ÷ ln(1 − 0.02) = ${(Math.log(0.1) / Math.log(0.98)).toFixed(1)}, so ${triesFor(0.02, 0.9)} tries.` },
  ],
};
