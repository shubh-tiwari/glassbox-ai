# 20 · Load balancer

A load balancer answers one question thousands of times a second: which server gets this request? Write the parts that make that answer good, and that keep it good when servers fail.

These are real components in small form, not a simulation. The page on the site puts them under load.

## Part 1: pick a server

Fill in `pick_least` and `pick_two` in `starter.py`.

- `pick_least` takes the server with the fewest requests.
- `pick_two` looks at two random servers and takes the better one. That sounds worse, but it still works when the load numbers are old, because not everyone runs to the same server.

## Part 2: notice a dead server

Fill in `HealthChecker`. One failed probe can be bad luck, so a server changes state only after several probes in a row that say so. If every server looks dead, the checker is probably wrong, so use them all.

## Part 3: retry, but not forever

Fill in `RetryBudget` and `call`. A retry should go to a different server. And when everything fails at once, retries multiply the traffic just when the servers can take it least. A budget allows them only as a small share of normal requests.

## Part 4: size the fleet

Fill in `servers_needed`, a sum worth being able to do on paper.

```
requests being worked on = requests per second × seconds each
```

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give servers different sizes, and pick by load divided by size.
- Bring a recovered server back slowly, instead of giving it a full share at once.
- Send the same user to the same server with consistent hashing. What happens when a server is added?
