# 40 · Structured output

Make any model return exactly the JSON your program expects, by blocking every token that does not fit.

## Part 1: follow the template

Fill in `extend`, `complete`, `Matcher.step` and `walk`. After every symbol, the matcher knows where in the template you can be.

## Part 2: from symbols to tokens

Fill in `allowed_tokens`. Tokens do not respect the parts: one token may end a number, close the object and more. Follow all of its symbols.

## Part 3: choose

Fill in `masked`. This is the only place where the model's chances are changed.

## Part 4: write

Fill in `forced_text`, which finds text that needs no model at all, and `generate`. Even a model that chooses at random now writes valid JSON, unless it runs out of tokens.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Use `forced_text` inside `generate`. How many model calls does it save?
- Our digits may start with 0, which JSON does not allow. Add a kind of part for whole numbers.
- Add a part for lists. Why is a set of places no longer enough once lists may contain lists?
