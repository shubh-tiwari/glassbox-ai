"""A cache in parts: two ways to throw things out, reads and writes, one fetch for many readers, and sizing.

Fill in every TODO, then run pytest. Times are in seconds and are passed in as `now`.
"""

import threading
from collections import OrderedDict


class Cache:
    """Room for `size` items. When full, the least recently used one leaves. Copies expire after `ttl` seconds."""

    def __init__(self, size, ttl=float("inf")):
        self.size, self.ttl = size, ttl
        self.items = OrderedDict()  # key -> (value, time when it expires); least recently used first

    def get(self, key, now):
        """The value, or None if there is no copy or it has expired. Using a copy makes it the most recent."""
        # TODO 1. Look the key up. An expired copy (now >= expires) counts as missing: call self.delete(key).
        # TODO 2. Move a copy that was used to the end: self.items.move_to_end(key).
        raise NotImplementedError("Cache.get")

    def set(self, key, value, now):
        """Store a copy and make it the most recent. Evict only if a new key needs room."""
        # TODO 3. Make room first with self.evict(), but only if the key is new and the cache is full.
        # TODO 4. Store the value with the time when it expires, at the end.
        raise NotImplementedError("Cache.set")

    def evict(self):
        """Throw out the least recently used item."""
        # TODO 5. The least recently used item comes first in self.items.
        raise NotImplementedError("Cache.evict")

    def delete(self, key):
        """Forget the copy, if there is one."""
        self.items.pop(key, None)


class FadingCache(Cache):
    """Throws out the least used item instead. Counts are halved by fade(), so old fame wears off."""

    def __init__(self, size, ttl=float("inf")):
        super().__init__(size, ttl)
        self.uses = {}

    def get(self, key, now):
        value = super().get(key, now)
        if value is not None:
            self.uses[key] += 1
        return value

    def set(self, key, value, now):
        super().set(key, value, now)
        self.uses.setdefault(key, 1)

    def delete(self, key):
        super().delete(key)
        self.uses.pop(key, None)

    def evict(self):
        """Throw out the item with the fewest uses. On a tie, the least recently used of them."""
        # TODO 6. Remove it from self.items and from self.uses.
        raise NotImplementedError("FadingCache.evict")

    def fade(self):
        """Halve every count."""
        # TODO 7.
        raise NotImplementedError("fade")


def read(cache, key, load, now):
    """The value from the cache, or from load(key), which is slow. What was loaded is stored."""
    # TODO 8. None means there is no usable copy.
    raise NotImplementedError("read")


def write(cache, key, value, save):
    """Change the source with save(key, value), then delete the copy. In that order."""
    # TODO 9.
    raise NotImplementedError("write")


class OneFetch:
    """Many threads may ask for the same key at once. Only one of them fetches."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = {}  # key -> the fetch in progress

    def get(self, key, load):
        """Call load(key), unless another thread is already doing so. Then wait for its answer instead.

        If load fails, everyone who waited gets the same exception. The next call starts a new fetch.
        """
        # TODO 10. Holding self.lock, look in self.running. If nobody is fetching this key, add a Fetch: you are first.
        # TODO 11. First: call load(key) WITHOUT the lock, keep its value or error in the Fetch, remove the Fetch
        #          from self.running (with the lock), then wake the others with fetch.done.set().
        # TODO 12. Others: fetch.done.wait(). Then everyone raises fetch.error, or returns fetch.value.
        raise NotImplementedError("OneFetch.get")


class Fetch:
    """One fetch in progress, shared by everyone who waits for it."""

    def __init__(self):
        self.done = threading.Event()
        self.value = None
        self.error = None


def popular_share(top, items):
    """The share of reads that go to the `top` most popular items, if the item at rank r is read 1/r as often as the first."""
    # TODO 13. Add up 1/r for the top ranks, and divide by the same sum over all ranks. Ranks start at 1.
    raise NotImplementedError("popular_share")


def hit_rate_needed(per_second, database, target=1.0):
    """The share of reads the cache must answer, so that the database stays at `target` of what it can do.

    0.625 means 62.5%. Never below 0.
    """
    # TODO 14. How many reads may reach the database? The cache must catch the rest.
    raise NotImplementedError("hit_rate_needed")
