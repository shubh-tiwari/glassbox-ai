import type { AgentStage } from "./agents";

export const COMPUTER_USE_STAGE: Omit<AgentStage, "id"> & { readonly id: "computer-use" } = {
  id: "computer-use",
  name: "Computer use",
  questions: [
    {
      id: "cu-1",
      kind: "concepts",
      q: "When would you let an agent use the screen, and when would you rather give it an API?",
      a: "Use an API whenever there is one. A call is exact, fast and cheap, and it tells you if it failed. Using the screen takes many steps, each with a picture, and each can go wrong. It is worth it for apps without an API, for old programs, for tests of the interface itself, and for rare tasks where building a connection would not pay off. Many good agents mix both: they fetch and save data by API and use the screen only for the part that needs it.",
      follow: ["What lies between the two? (Driving the page by its elements, with a tool such as Playwright.)"],
    },
    {
      id: "cu-2",
      kind: "systems",
      q: "Your agent often clicks next to small buttons. What do you check, and what do you change?",
      a: "First check the scaling: the model answers in pixels of its picture, and these must be turned into pixels of the screen. Many screens also have two real pixels for each logical one. Then see whether the picture was made smaller on the way, because the model has a size limit. If all that is right, let it ask for a close-up before small targets, use the app's list of elements where there is one, or use the keyboard: Tab and Enter need no aim.",
      follow: ["How do you tell a scaling mistake from poor aim? (Scaling is off by the same factor each time, and more so far from the top left corner.)"],
    },
    {
      id: "cu-3",
      kind: "systems",
      q: "How does the agent find out that an action did not work?",
      a: "Take a new picture after each action and compare it with what should have changed: the menu is open, the field shows the value. If nothing changed, try again, but not forever. After two or three equal tries, do something else, or stop and report. Wait until the page is still before looking, or the agent judges a half-loaded page. At the end, check the result in another way if you can, for example in the database.",
      follow: ["Why is trying again dangerous for some buttons? (Pay or Send may have worked the first time.)"],
    },
    {
      id: "cu-4",
      kind: "systems",
      q: "What can go badly wrong when an agent controls a real computer, and how do you limit it?",
      a: "It reads whatever is on the screen, so a web page or an email can contain instructions meant for it. It may also click something that cannot be undone. So run it in a separate machine without private files, sign it in with an account that can do little, and allow only the sites it needs. Ask a person before it pays, sends, deletes or accepts terms. Keep the pictures and actions as a record, and have a button that stops it at once.",
      follow: ["Should the agent type passwords? (Better not. Sign in for it, so that the password never reaches the model.)"],
    },
    {
      id: "cu-5",
      kind: "theory",
      q: "Why do costs grow so fast with the number of steps, and what helps?",
      a: "Each step sends the whole history again. If all pictures stay in it, step 50 reads 50 pictures, so the total grows with the square of the steps. Keep only the last few pictures and a short text of what was done before. Prompt caching makes the repeated part cheap, but removing old pictures breaks the cache, so remove them in larger batches instead of one at each step. Also let the model give several actions at once when nothing can go wrong between them.",
      follow: ["What may get lost with the old pictures? (Values seen earlier. So have the agent write them down.)"],
    },
  ],
  compute: [
    { id: "cu-c1", kind: "systems", q: "A model got a picture 1,024 pixels wide of a screen 2,560 pixels wide. It wants to click at x = 300 in the picture. Where is that on the screen?", answer: 750, unit: "pixels", tolerance: 0.005, working: "2,560 ÷ 1,024 = 2.5, and 300 × 2.5 = 750." },
    { id: "cu-c2", kind: "systems", q: "An agent takes 40 steps with one new picture of 1,000 tokens each, and sends all pictures so far in every step. How many picture tokens does it send in total?", answer: 820000, unit: "tokens", tolerance: 0.01, working: "1 + 2 + … + 40 = 40 × 41 ÷ 2 = 820 pictures, so 820,000 tokens. With only the last 3 pictures it would be 117,000." },
  ],
};
