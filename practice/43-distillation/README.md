# 43 · Distillation

Teach a small model with the answers of a large one: with all its chances, not only its favourite.

## Part 1: soften

Fill in `soften` and `kl`. A temperature above 1 shows which wrong answers the teacher finds nearly right.

## Part 2: two sources

Fill in `distill_loss`. It mixes true labels with the teacher's chances, and works for examples that nobody has labelled. The factor temperature² keeps the two parts in balance when you change the temperature.

## Part 3: train

Fill in `train_student`. One test gives the student only a few true labels and many unlabelled examples.

## Part 4: language models

Fill in `answer_loss`, which compares the two models at every token of an answer, and `best_match`, which shows what the direction of the KL divergence does to a student that cannot do everything.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Give the teacher a mistake: swap two of its classes in one region. How large must `truth` be before the student recovers?
- Replace the student by a network with one hidden layer.
- In `answer_loss`, who wrote the answers? Think about what changes if the student writes them and the teacher only judges.
