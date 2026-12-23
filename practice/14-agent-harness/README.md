# 14 · Agent harness

An agent is a model in a loop. The harness is everything else: what happens when a tool fails, when the process dies, when the model goes in circles, and when it wants to delete something. This is a small one that really works. You can connect it to a real model.

There are no API calls. The tests use scripted models, so every failure happens on purpose.

## Part 1: tools that fail

Fill in `call_tool` in `starter.py`. Retry with growing waits, and treat a call that hangs like one that failed. Without the timeout, one hung call holds the run forever.

## Part 2: runs that go nowhere

Fill in `is_repeating` and `compact`. The first notices a model doing the same thing three times. The second keeps the context from filling up. They belong together: a run that never fills its context has one less thing to stop it.

## Part 3: the loop

Fill in `run_agent`. It adds two more safeguards:

- **Approval.** Risky tools wait for a person. If nobody can be asked, the answer is no.
- **Checkpoints.** The messages are saved after every turn, so a new process can carry on where the last one died.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Connect a real model. Only the `model` function changes.
- Call `compact` inside `run_agent`, at 80% of your model's context window.
- A crash after a tool ran but before the save repeats that tool call. Give each call an ID, so that a tool such as `send_email` can refuse to run twice.
- Send tool errors back to the model instead of ending the run. When is that better?
