# Motion plan

The home flow moves, and most pages inside do not. This is the plan for bringing them to life.

## Rules
1. **Motion shows the mechanism.** Whatever moves is a quantity the page already calculates. Nothing moves for decoration.
2. **A page plays once, then rests** on the finished picture. It never loops.
3. **The reader is in charge.** Every page has the same bar: play, pause, replay, and a slider to scrub.
4. **Dragging a slider shows the finished result at once**, so designs can be compared. Buttons that load an example play it.
5. **Nothing below the figure may jump** while it plays.
6. **Reduced motion:** the page opens on the finished picture. Play still works when pressed.
7. The clock stops while the figure is off screen.

## Shared part
`apps/web/src/components/motion.tsx`: `usePlayer(seconds)` is a clock from 0 to 1; `PlayerBar` draws its controls. A page turns the clock into its own unit: milliseconds, messages, stages.

## Round 1
- [x] Player
- [x] Text model map, Image model map: the data travels the wires and boxes light up as it passes
- [x] Continuous batching: one clock runs both schedules; requests queue, take slots and leave
- [x] MCP and A2A: messages cross the wire one at a time

## Round 2: things that arrive one by one
- [x] Sampling: tokens drop onto the bar and the counts build up
- [x] Attention: the reading token walks along the sentence
- [x] Memory retrieval: notes are scored, sorted, and the best slide into the prompt
- [x] GPU memory budget: requests load until the memory is full
- [x] Evals: test results arrive and the interval narrows

## Round 3: systems under load
- [x] RAG system: questions flow through and drop out where they get lost
- [x] LLM serving stack: requests arrive, pile up, and fill the batch of each GPU
- [x] Agent harness: tasks wait, run, hang or finish (crashes are counted, not drawn: 30 s is too short to see)
- [x] Eval pipeline: the changes of a year run through, and stop where the pipeline stops them

## Round 4: sizes that change
- [x] KV cache: the drawer plays one request with the shared player; buttons and dragging still set an exact token count
- [x] LoRA: the change is built up one pattern at a time, and B and A grow with it
- [x] Parameter budget: weights are counted layer by layer; a new shape glides instead of playing
- [x] Agent loop, Diffusion sampler, Diffusion training, SFT vs. DPO, Next-token trainer: move to the shared player and open playing
