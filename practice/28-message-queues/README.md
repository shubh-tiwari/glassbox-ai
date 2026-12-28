# 28 · Message queues and retries

A shop puts its orders in a queue, and workers charge the cards. Write the queue, so that a crash loses no order and nobody pays twice.

These are real components in small form. Time is a number you pass in, so the tests can jump ahead an hour without waiting.

## Part 1: hand out, hide, confirm

Fill in `take` and `confirm` of `Queue` in `starter.py`. A taken message is not deleted. It is hidden, and comes back if nobody confirms it in time. That is how the queue survives a worker that dies without a word.

Each time a message is handed out it gets a new **receipt**. A worker that was too slow holds an old one, and must not be able to confirm a message that someone else is working on.

## Part 2: more time, and trying again

Fill in `extend`, `give_back` and `pause`. After too many tries, `take` sets the message aside, where a person can look at it.

## Part 3: charge once

Fill in `CardFirm.charge`. A queue that never loses a message will sometimes deliver one twice. So the same key must have the same effect once or ten times. This is called **idempotency**.

## Part 4: the worker

Fill in `work`. The order of the steps decides whether a crash loses the order or repeats it.

## Part 5: on paper

Fill in `drain_seconds`: how long does a burst hurt after it is over?

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Two orders of one customer must stay in order. What has to change in `take`?
- The shop saves an order in its database, then crashes before it sends the message. How do you avoid that? Look up the outbox pattern.
- `answers` grows forever. When is it safe to forget a key?
