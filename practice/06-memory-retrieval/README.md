# 06 · Memory retrieval

An agent can't put everything it knows into every prompt. It stores notes, and for each question it fetches the few that matter. Build that search.

`expected.json` holds twelve memories, the same twelve the visualizer shows.

## Part 1: turn text into vectors

Fill in `terms`, `unit_vector` and `build_index` in `starter.py`.

```
idf    = ln((N + 1) ÷ (df + 1)) + 1     rarer terms count for more
weight = count × idf                    then scale the vector to length 1
```

## Part 2: rank and retrieve

Fill in `rank` and `retrieve`. The score is the dot product of two unit vectors, which is their **cosine similarity**: 1 for identical texts, 0 for texts with no terms in common.

`k` and `min_score` decide what reaches the prompt. A larger `k` is less likely to miss something and more likely to add noise the model has to read past.

## Where it breaks

One test asks "Where do I leave my automobile?". There is a memory about car parking, and this method cannot find it, because the two share no words. Embedding models exist to fix that: they place texts with similar meaning close together. The ranking step stays the same.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Swap TF-IDF for a real embedding model and keep `rank` as it is.
- Combine both scores (hybrid search), and check it finds the car parking memory.
- Add a recency bonus so that newer memories win ties.
