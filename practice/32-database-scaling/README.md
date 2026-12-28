# 32 · Database scaling

A database that outgrows one machine. Write the parts that copy its data, split it up, and put the answers back together.

These are real components in small form. Machines are plain objects, and a copy only catches up when you tell it to, so the tests can freeze it in the worst moment.

## Part 1: a leader and its copies

Fill in `write`, `catch_up`, `read` and `fail_over` of `Group` in `starter.py`. The leader keeps a **log**: every change, in order. A copy is always at some position in that log. That one number answers three questions:

- What does this copy still miss?
- Is it far enough to show people what they just saved?
- What is lost if the leader dies now?

## Part 2: which shard?

Fill in `by_remainder`, `moved` and `Ring`. Both ways spread customers evenly. The difference shows on the day you add a shard: count how many customers have to move.

## Part 3: ask every shard

Fill in `newest`. A question that does not name a customer goes to all shards. Take only what you need from each.

## Part 4: on paper

Fill in `machine_load` and `copies_needed`. For some traffic no number of copies is enough. Your function should say so.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- The old leader comes back and still takes writes. Now there are two leaders. How do the copies know which one to follow? Look up fencing tokens, or terms in Raft.
- After `fail_over`, a person may hold a position the new leader has not reached yet. What should `read` tell them?
- Customers must be able to order while their shard moves. In which order do you copy, switch and delete?
