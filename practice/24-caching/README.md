# 24 · Caching

A cache keeps copies of slow answers close by. Keeping them is easy. The hard parts are what to throw out, when a copy is too old, and what happens when many readers miss at the same moment. Write those parts.

These are real components in small form, not a simulation. The page on the site puts them under load.

## Part 1: throw out what was not used lately

Fill in `Cache` in `starter.py`. It has room for `size` items. When it is full, the item that has gone unused the longest leaves (LRU).

A copy also has a lifetime. The time is passed in as `now`, so the tests never have to wait.

## Part 2: throw out what is used least

Fill in `FadingCache.evict` and `FadingCache.fade`. It counts uses, so a job that reads a thousand items once cannot push out the favourites. The counts are halved now and then, or yesterday's favourites would stay forever.

## Part 3: read and write

Fill in `read` and `write`. A read tries the cache first, and only then the slow source. A write changes the source first and deletes the copy second. Do it the other way round and a reader in between puts the old value straight back.

## Part 4: one fetch for everyone

Fill in `OneFetch`. When a popular copy runs out, a hundred readers miss at once. Only the first may ask the database. The others wait and share its answer. The tests use real threads.

## Part 5: how much must the cache catch?

Fill in `popular_share` and `hit_rate_needed`, two sums worth being able to do before you buy anything.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Serve the old copy while one reader fetches the new one, so nobody waits.
- Remember for a few seconds that an item does **not** exist, so that asking for it again is cheap too.
- `write` can still lose a race: a reader fetches the old value before the write and stores it after the delete. Which lifetime limits the damage? How would a version number stop it?
