# 49 · Computer use

Build the parts of an agent that sees a picture of the screen and clicks.

## Part 1: aim

Fill in `to_screen` and `hit_chance`. A forgotten scale is the most common reason why an agent clicks in the wrong place.

## Part 2: look closer

Fill in `close_up`, which picks the part of the screen for a second look, and `element_at`, which finds what lies under a click.

## Part 3: wait

Fill in `wait_until_still`. It compares pictures until nothing changes, so no model has to look at a half-loaded page.

## Part 4: check every action

Fill in `run`, the loop that notices when an action does nothing and stops, and `picture_tokens_sent`, which shows why old pictures should go.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Drive a real page with Playwright: use `page.screenshot()` for `look` and `page.mouse.click()` for `act`.
- Let `run` ask a person before actions on a list, such as "send" or "delete".
- Give `wait_until_still` a part of the screen to ignore, such as a clock or a blinking cursor.
