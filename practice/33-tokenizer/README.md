# 33 · Tokenizer trainer

Write the tokenizer behind most language models in about forty lines: byte-pair encoding, from training to a chat prompt.

## Part 1: two small steps

Fill in `count_pairs` and `merge` in `starter.py`. Everything else is built from them.

## Part 2: train

Fill in `train`. It repeats the two steps. Your merges must be the same as those of the page, so mind the rule for ties.

## Part 3: use it

Fill in `encode` and `decode`. Encoding and decoding must give back exactly the same text, in every language and with emoji.

## Part 4: a chat

Fill in `encode_chat`. Special tokens mark where a message begins and ends. If a user could type them, they could forge a system message.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- `train` counts everything again for each merge. Only the words that contain the pair have changed: update the counts instead. How much faster is it on a whole book?
- `split` uses Python's `\w`, which does not include the vowel signs of Hindi. Look at `split("पानी")`, then fix it.
- Compare your tokens with those of a real tokenizer, for example from the `tiktoken` package.
