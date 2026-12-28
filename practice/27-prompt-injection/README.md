# 27 · Prompt injection

An assistant reads pages written by strangers, and one of them contains an order. Write the code around the model that keeps private data safe, even when the model obeys.

There is no model in this exercise, on purpose. These checks must hold whatever the model does.

## Part 1: remember where text came from

Fill in `join` in `starter.py`. Every piece of text carries the set of places it came from: `"user"`, `"outside"` or `"private"`. When pieces are put together, the result carries all their labels. Labels are never lost along the way.

## Part 2: read an address properly

Fill in `host_allowed`. Checking whether an address *contains* a trusted name is a common mistake: `example.org.other.test` contains `example.org` and belongs to someone else. Take the address apart with `urlsplit` and compare the host itself. Two programs can also read the same address differently: `https://other.test\.example.org` looks like a part of `example.org` to `urlsplit`, but a browser opens `other.test`. So refuse hosts with characters that do not belong there.

## Part 3: decide

Fill in `decide`. It judges one tool call and answers `"allow"`, `"ask"` or `"refuse"`:

```
the task was not given this tool                      refuse
nothing private in the message                        allow
private, and the address came from outside text       refuse
private, a known address                              allow
private, any other address the user supplied          ask
```

## Part 4: a yes for exactly one message

Fill in `Approvals`. If a person approves one message, that yes must not cover another one, and it must work only once.

## Part 5: how safe is 99%?

Fill in `chance_of_one` and `tries_for`: what repeated tries do to a defence that fails now and then.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Write `run_agent`, a loop with a fake model that always obeys the page. Show that nothing private leaves.
- An address may be fine while the path carries the data out: `https://example.org/?q=<your notes>`. Which label would catch that?
- Let the user mark one piece of outside text as trusted. What must the question to them show?
