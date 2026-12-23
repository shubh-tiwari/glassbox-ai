# 05 · Agent loop

An agent is a model in a loop with tools. Write the loop, then work out what it costs.

## Part 1: the loop

Fill in `run_agent` and `call_tool` in `starter.py`.

1. Send the model every message so far.
2. If it answers, stop.
3. If it asks for a tool, run it, append the result, and go round again.

No API key is needed: the tests use a scripted stand-in for the model.

Two details separate a loop that works from one that breaks:

- **A tool failure is a result, not a crash.** Return the error as text so the model can try something else.
- **There is a turn limit.** Without it, a confused model loops forever and you pay for it.

## Part 2: the bill

Fill in `simulate`. The model sees the whole conversation on every turn, so the input grows each time:

```
context on turn t = fixed + (t − 1) × (output + tool result)
```

With a 6,000-token prompt, 500 tokens of output and 3,000 of tool result, 25 turns send 1,200,000 input tokens in total, though the context never passes 90,000.

- **Prompt caching** makes tokens already sent last turn cost a tenth as much. It cuts this run's cost by 77%.
- **Compaction** replaces the history with a summary when the context gets too long. It keeps the run inside the window, but details not in the summary are lost, and the new summary has to be written to the cache.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Connect a real model behind `model(messages)`.
- Truncate long tool results before appending them, and compare the cost.
- Detect a model that calls the same tool with the same arguments three times, and stop it.
