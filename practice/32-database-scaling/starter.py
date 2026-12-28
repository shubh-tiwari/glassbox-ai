"""A small database that grows: leader and copies, shards on a ring, and questions that ask every shard.

Fill in every TODO, then run pytest. Everything runs in memory, and a copy only catches up when you tell it to, so nothing here has to wait.
"""

import bisect  # noqa: F401 (insort and bisect_left help with the ring)
import heapq  # noqa: F401 (nlargest)
import math  # noqa: F401 (you will need it)


def place(text):
    """A well-mixed number from 0 to 2**32 - 1 for a text. Given: always the same, unlike Python's own hash()."""
    h = 0x811C9DC5
    for byte in text.encode("ascii"):
        h = (h ^ byte) * 0x01000193 & 0xFFFFFFFF
    h = (h ^ h >> 16) * 0x85EBCA6B & 0xFFFFFFFF
    h = (h ^ h >> 13) * 0xC2B2AE35 & 0xFFFFFFFF
    return h ^ h >> 16


# Part 1: one leader, some copies


class Machine:
    """Holds a log of changes and the data that results from it. Given."""

    def __init__(self):
        self.log = []  # (key, value), oldest first
        self.data = {}

    def apply(self, change):
        self.log.append(change)
        key, value = change
        self.data[key] = value


class Group:
    """One leader and its copies. All of them hold the same data, sooner or later."""

    def __init__(self, copies=2):
        self.leader = Machine()
        self.copies = [Machine() for _ in range(copies)]

    def write(self, key, value, wait_for=0):
        """Apply the change on the leader and return its position: the length of the leader's log.

        wait_for: before you return, this many copies must have caught up (the first ones in self.copies).
        """
        # TODO 1. Apply on the leader, let the first wait_for copies catch up, return the position.
        raise NotImplementedError("write")

    def catch_up(self, copy, most=None):
        """Apply the leader's changes that this copy misses, in order. At most `most` of them, or all if None."""
        # TODO 2. A copy's log is always the start of the leader's log. So its length tells you what is missing.
        raise NotImplementedError("catch_up")

    def read(self, key, at_least=0):
        """Read the key, or None if there is none.

        Use the first copy that has at least `at_least` changes. If no copy is that far, ask the leader.
        A person who just saved something passes the position they got from write, and so never misses it.
        """
        # TODO 3. Look for a copy that is far enough. The value may be missing: use .data.get(key).
        raise NotImplementedError("read")

    def fail_over(self):
        """The leader is dead. The copy with the longest log takes over and is no longer a copy.

        Returns the changes that are lost: those only the old leader had.
        """
        # TODO 4. Pick the copy with the longest log, move it out of self.copies, and work out what only the old leader had.
        raise NotImplementedError("fail_over")


# Part 2: which shard?


def by_remainder(key, shards):
    """The number of the shard: place(key) divided by the number of shards, and what is left over."""
    # TODO 5. One line, with place.
    raise NotImplementedError("by_remainder")


class Ring:
    """Every shard sits at many places on a circle. A key belongs to the next place at or after its own."""

    def __init__(self, shards=0, points=100):
        self.points = points
        self.places = []  # (place, shard), sorted
        for shard in range(shards):
            self.add(shard)

    def add(self, shard):
        """Put the shard at place(f"shard-{shard}/{i}") for i from 0 to points - 1. Keep self.places sorted."""
        # TODO 6. Insert (place, shard) pairs so that the list stays sorted.
        raise NotImplementedError("add")

    def find(self, key):
        """The shard of the key. After the last place, the circle starts again at the first."""
        # TODO 7. Search for the first place at or after place(key). What if there is none?
        raise NotImplementedError("find")


def moved(keys, before, after):
    """How many keys change their shard? before and after are functions from a key to a shard."""
    # TODO 8. Count them.
    raise NotImplementedError("moved")


# Part 3: ask every shard


def newest(shards, count):
    """The newest orders of all shards together, newest first.

    Each shard is a list of (time, order), oldest first. Take no more than `count` from any shard:
    in a real database, everything else would travel over the network for nothing.
    """
    # TODO 9. Take the end of each list, then keep the newest of all of them.
    raise NotImplementedError("newest")


# Part 4: on paper


def machine_load(reads, writes, shards, copies, read_time, write_time, ask_all=0):
    """Share of the time one machine is busy. Above 1 the line only grows.

    copies counts all machines with the same shard, the leader included.
    Every machine of a shard repeats all of its writes, but each read goes to only one of them.
    ask_all is the share of reads that must ask every shard. They cost work on all of them.
    """
    # TODO 10. Add the share for writes and the share for reads.
    raise NotImplementedError("machine_load")


def copies_needed(reads, writes, shards, read_time, write_time, target, ask_all=0):
    """The fewest machines per shard that keep the load at or below target. math.inf if no number is enough."""
    # TODO 11. Work out the writes alone and the reads alone, for one machine. How many machines must share the reads?
    raise NotImplementedError("copies_needed")
