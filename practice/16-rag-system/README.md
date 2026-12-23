# 16 · RAG system

Retrieval-augmented generation (RAG) means: find the right text first, then let the model answer from it. Build the whole pipeline except the two models it calls, one for embeddings and one for answers.

These are real components in small form. The page on the site simulates the same pipeline on a library of up to a million documents.

## Part 1: chunk

Fill in `chunk` in `starter.py`. Overlap matters: without it, an answer that falls on a boundary is cut in two, and no search can find it whole.

## Part 2: search

Fill in `KeywordIndex.score` and `search`. This is BM25, the standard keyword search. It finds error codes and names that embeddings blur together. But ask about a "refund policy" and it misses "get your money back".

## Part 3: fuse and rerank

Fill in `fuse` and `rerank`. Fusion merges the keyword list with an embedding list by rank, so each covers for the other. Reranking then reads the best few candidates closely, which is too slow to do for the whole library.

## Part 4: prompt and measure

Fill in `build_prompt` and `recall_at_k`. The prompt tells the model it may say "not found". Recall is the first number to check when answers are bad: if the right chunk never arrives, no prompt can fix it.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Add an embedding model for the second list, and measure recall with keyword, embedding and both.
- Split on headings and paragraphs instead of a fixed number of words.
- Filter by permission **before** searching. Why is it not enough to hide results afterwards?
