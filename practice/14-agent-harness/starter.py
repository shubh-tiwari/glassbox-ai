"""An agent harness: the loop around a model that keeps a long run safe, bounded and restartable. Fill in every TODO, then run pytest.

The model is any function that takes the messages so far and returns its next action:
  {"tool": name, "args": {...}}   call a tool
  {"final": text}                 finish with an answer
Messages are dicts with a "role" and "content". tools maps each name to a function.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class ToolFailed(Exception):
    """A tool still failed after every retry."""


class FileStore:
    """Saves the messages of one run to a JSON file. Written for you."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else None

    def save(self, messages):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(messages))
        temporary.replace(self.path)  # a crash half way through leaves the old file intact


def with_timeout(function, args, seconds):
    """Call function(**args), but give up with TimeoutError after `seconds`. Written for you.

    Python cannot stop a thread, so a call that hangs is abandoned, not killed.
    A real harness runs tools in a separate process or container, which it can kill.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(function, **args).result(timeout=seconds)
    finally:
        pool.shutdown(wait=False)


def call_tool(function, args, retries, timeout, sleep=time.sleep):
    """Call a tool, retrying after any exception, a timeout included. Returns its result.

    Wait 1, 2, 4, ... seconds between tries, using `sleep`.
    After the first try and `retries` more, raise ToolFailed.
    """
    # TODO 1. Try up to retries + 1 times. Use with_timeout, and return the result as soon as one try works.
    # TODO 2. After a failed try, sleep 1, 2, 4, ... seconds. After the last one, raise ToolFailed instead.
    raise NotImplementedError("call_tool")


def is_repeating(messages, times):
    """True if the last `times` actions of the assistant are all the same."""
    # TODO 3. Collect the content of every assistant message, and compare the last `times` of them.
    raise NotImplementedError("is_repeating")


def compact(messages, max_chars, keep, summarize):
    """Shorten a long history: keep the task and the last `keep` messages, and summarize what lies between.

    Returns messages unchanged if their contents add up to at most max_chars, or if nothing lies between.
    summarize takes a list of messages and returns text. Put the text in one message with role "summary".
    """
    # TODO 4. Add up the lengths of str(content). Return early if the history is short enough.
    # TODO 5. Return the first message, one summary message, and the last `keep` messages.
    raise NotImplementedError("compact")


def run_agent(model, tools, task, store, *, max_turns=25, retries=3, timeout=60, risky=(), approve=None, sleep=time.sleep):
    """Run the loop until the model finishes or a limit is hit. Returns {"status", "answer", "turns"}.

    status is "done", "turn_limit" or "tool_failed". turns counts the model calls made by this call of run_agent.

    1. Start from the saved messages if there are any, otherwise from the task.
    2. Each turn, ask the model for an action.
    3. If the tool is in `risky`, call approve(action) first. If it says no, tell the model instead of running it.
    4. Add the action and the result to the messages, then save. A crash loses at most the turn in progress.
    5. After 3 identical actions, add a note telling the model to try something else.
    """
    # TODO 6. Load the saved messages, or start with one user message holding the task.
    # TODO 7. For each turn, ask the model. Return if it is finished.
    # TODO 8. Check for approval, then call the tool. Return if it raises ToolFailed.
    # TODO 9. Add the action and the result, add a note if the model is repeating itself, and save.
    raise NotImplementedError("run_agent")
