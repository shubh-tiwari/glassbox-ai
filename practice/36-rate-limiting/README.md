# 36 · Rate limiting

Build the gate in front of an API. It has to be fair, exact when many requests arrive together, and polite when it says no.

Time is always passed in as a number, so nothing here has to wait.

## Part 1: windows

Fill in `FixedWindow` and `SlidingWindow` in `starter.py`. The tests show the weak spot of the first: around a border, twice the limit passes. Then write `sliding_estimate`, which needs only two numbers per user.

## Part 2: the token bucket

Fill in `TokenBucket`. It sets the steady rate and the size of a burst separately, and no background job has to fill it. One test lets many threads ask at the same moment. If checking and taking are two steps, too many get through.

## Part 3: count work

Fill in `Budget`. When a call to a language model starts, nobody knows how long the answer will be. So reserve the most, and give back the rest.

## Part 4: a polite client

Fill in `call`. It waits as long as it was told, adds a little chance, and knows when to stop.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- `Budget` keeps a bucket for every user forever. When is it safe to delete one?
- Move the bucket into Redis. Which part has to be a script that runs inside Redis, and whose clock do you use?
- Two requests that arrive together can both create a bucket in `Budget.begin`. Can you make that go wrong, and fix it?
