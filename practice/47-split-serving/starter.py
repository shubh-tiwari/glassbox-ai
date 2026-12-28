"""Prefill and decode: let one GPU do both, or give each job its own GPU, and measure what people feel.

Fill in every TODO, then run pytest.
A request is a dict: "arrive" (seconds), "prompt" and "answer" (tokens, at least 2). Requests are sorted by arrival.
All servers here have enough memory for every cache.
"""

import math

WEIGHTS = 16e9  # bytes of an 8B model
CACHE = 131_072  # bytes of cache for one token
MEMORY = 2e12  # bytes a GPU gets from its memory each second
COMPUTE = 25_000  # tokens a GPU can calculate each second
TOGETHER = 2048  # whole prompts are read together up to this many tokens


def step_seconds(read, writes, cache_tokens):
    """Seconds of one step. It reads `read` prompt tokens and writes one token for each of `writes` answers.

    First all weights and the caches of the answers (cache_tokens tokens in all) come out of memory. Then every token,
    read or written, is calculated.
    """
    # TODO 1.
    raise NotImplementedError("step_seconds")


def move_seconds(prompt, link):
    """Seconds to send the cache of a prompt over a link with `link` gigabits a second. A byte has 8 bits."""
    # TODO 2.
    raise NotImplementedError("move_seconds")


def plan_step(waiting, chunk):
    """What to read in the next step. waiting: the prompt tokens still to read for each request, in order of arrival.

    Returns a list with the tokens to read now, for the first requests in the queue. It may be shorter than waiting.
    chunk > 0: at most chunk tokens in total, in order. The last prompt may be cut.
    chunk == 0: whole prompts only, in order, up to TOGETHER tokens in total. But the first one is always read, however
    long it is. Stop at the first prompt that does not fit.
    """
    # TODO 3.
    raise NotImplementedError("plan_step")


def feel(arrive, tokens):
    """What a person feels. tokens: the times at which the tokens appeared.

    Returns (seconds until the first token, longest pause between two tokens).
    """
    # TODO 4.
    raise NotImplementedError("feel")


def serve_shared(requests, chunk):
    """One GPU that reads and writes. Returns `feel` for every request, in their order.

    Each step reads what plan_step says, and writes one token for every answer that has begun before this step.
    All tokens appear at the end of the step. When a prompt has been read completely, that step also gives its first
    token, and it is written on from the next step. The cache of an answer has its prompt and the tokens it already has.
    With nothing to do, the GPU waits for the next arrival. A request that arrives during a step is seen after it.
    """
    now, coming, queue, active, tokens = 0.0, 0, [], [], [[] for _ in requests]
    left = [r["prompt"] for r in requests]
    # TODO 5. Loop until everything is answered: take in arrivals, plan, move the clock, hand out tokens.
    raise NotImplementedError("serve_shared")


def read_and_move(requests, link):
    """One GPU that only reads, with chunk 0, and sends every cache on. Returns when each cache has arrived.

    A step here writes nothing. The link sends one cache after the other, in order, while the GPU goes on reading.
    """
    # TODO 6.
    raise NotImplementedError("read_and_move")


def serve_split(requests, link):
    """One GPU reads, another one writes. Returns `feel` for every request.

    The first token appears when the cache arrives. The writing GPU takes in new answers before each step, and every step
    gives one more token to each of them.
    """
    # TODO 7. The loop of serve_shared, without the reading.
    raise NotImplementedError("serve_split")


def in_time(felt, first, pause):
    """The share of requests within both limits. felt: what the serve functions return. A limit itself is still fine."""
    # TODO 8.
    raise NotImplementedError("in_time")


def readers_needed(rate, prompt, busy=0.6):
    """How many GPUs must read, if `rate` requests with `prompt` tokens arrive each second?

    No GPU should calculate more than the share `busy` of the time, to have room for bursts. A whole number, at least 1.
    """
    # TODO 9.
    raise NotImplementedError("readers_needed")
