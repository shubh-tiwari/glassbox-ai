"""A cache in parts: two ways to throw things out, reads and writes, one fetch for many readers, and sizing.

Reference answer. Times are in seconds and are passed in as `now`.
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
        if key not in self.items:
            return None
        value, expires = self.items[key]
        if now >= expires:
            self.delete(key)
            return None
        self.items.move_to_end(key)
        return value

    def set(self, key, value, now):
        """Store a copy and make it the most recent. Evict only if a new key needs room."""
        if key not in self.items and len(self.items) >= self.size:
            self.evict()
        self.items[key] = (value, now + self.ttl)
        self.items.move_to_end(key)

    def evict(self):
        """Throw out the least recently used item."""
        self.items.popitem(last=False)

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
        victim = min(self.items, key=self.uses.get)  # min keeps the first of equals, and the oldest comes first
        del self.items[victim]
        del self.uses[victim]

    def fade(self):
        """Halve every count."""
        for key in self.uses:
            self.uses[key] /= 2


def read(cache, key, load, now):
    """The value from the cache, or from load(key), which is slow. What was loaded is stored."""
    value = cache.get(key, now)
    if value is None:
        value = load(key)
        cache.set(key, value, now)
    return value


def write(cache, key, value, save):
    """Change the source with save(key, value), then delete the copy. In that order."""
    save(key, value)
    cache.delete(key)


class OneFetch:
    """Many threads may ask for the same key at once. Only one of them fetches."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = {}  # key -> the fetch in progress

    def get(self, key, load):
        """Call load(key), unless another thread is already doing so. Then wait for its answer instead.

        If load fails, everyone who waited gets the same exception. The next call starts a new fetch.
        """
        with self.lock:
            fetch = self.running.get(key)
            first = fetch is None
            if first:
                fetch = self.running[key] = Fetch()
        if first:
            try:
                fetch.value = load(key)
            except Exception as error:
                fetch.error = error
            with self.lock:
                del self.running[key]
            fetch.done.set()
        fetch.done.wait()
        if fetch.error:
            raise fetch.error
        return fetch.value


class Fetch:
    """One fetch in progress, shared by everyone who waits for it."""

    def __init__(self):
        self.done = threading.Event()
        self.value = None
        self.error = None


def popular_share(top, items):
    """The share of reads that go to the `top` most popular items, if the item at rank r is read 1/r as often as the first."""
    return sum(1 / r for r in range(1, top + 1)) / sum(1 / r for r in range(1, items + 1))


def hit_rate_needed(per_second, database, target=1.0):
    """The share of reads the cache must answer, so that the database stays at `target` of what it can do.

    0.625 means 62.5%. Never below 0.
    """
    return max(0.0, 1 - database * target / per_second)
