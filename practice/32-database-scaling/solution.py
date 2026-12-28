"""A small database that grows: leader and copies, shards on a ring, and questions that ask every shard.

Reference answer. Everything runs in memory, and a copy only catches up when you tell it to, so nothing here has to wait.
"""

import bisect
import heapq
import math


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
        self.leader.apply((key, value))
        for copy in self.copies[:wait_for]:
            self.catch_up(copy)
        return len(self.leader.log)

    def catch_up(self, copy, most=None):
        """Apply the leader's changes that this copy misses, in order. At most `most` of them, or all if None."""
        missing = self.leader.log[len(copy.log):]
        for change in missing[:most]:
            copy.apply(change)

    def read(self, key, at_least=0):
        """Read the key, or None if there is none.

        Use the first copy that has at least `at_least` changes. If no copy is that far, ask the leader.
        A person who just saved something passes the position they got from write, and so never misses it.
        """
        machine = next((c for c in self.copies if len(c.log) >= at_least), self.leader)
        return machine.data.get(key)

    def fail_over(self):
        """The leader is dead. The copy with the longest log takes over and is no longer a copy.

        Returns the changes that are lost: those only the old leader had.
        """
        old = self.leader
        self.leader = max(self.copies, key=lambda c: len(c.log))
        self.copies.remove(self.leader)
        return old.log[len(self.leader.log):]


# Part 2: which shard?


def by_remainder(key, shards):
    """The number of the shard: place(key) divided by the number of shards, and what is left over."""
    return place(key) % shards


class Ring:
    """Every shard sits at many places on a circle. A key belongs to the next place at or after its own."""

    def __init__(self, shards=0, points=100):
        self.points = points
        self.places = []  # (place, shard), sorted
        for shard in range(shards):
            self.add(shard)

    def add(self, shard):
        """Put the shard at place(f"shard-{shard}/{i}") for i from 0 to points - 1. Keep self.places sorted."""
        for i in range(self.points):
            bisect.insort(self.places, (place(f"shard-{shard}/{i}"), shard))

    def find(self, key):
        """The shard of the key. After the last place, the circle starts again at the first."""
        i = bisect.bisect_left(self.places, (place(key), -1))
        return self.places[i % len(self.places)][1]


def moved(keys, before, after):
    """How many keys change their shard? before and after are functions from a key to a shard."""
    return sum(before(key) != after(key) for key in keys)


# Part 3: ask every shard


def newest(shards, count):
    """The newest orders of all shards together, newest first.

    Each shard is a list of (time, order), oldest first. Take no more than `count` from any shard:
    in a real database, everything else would travel over the network for nothing.
    """
    parts = [shard[-count:][::-1] for shard in shards] if count > 0 else []
    return heapq.nlargest(count, (order for part in parts for order in part))


# Part 4: on paper


def machine_load(reads, writes, shards, copies, read_time, write_time, ask_all=0):
    """Share of the time one machine is busy. Above 1 the line only grows.

    copies counts all machines with the same shard, the leader included.
    Every machine of a shard repeats all of its writes, but each read goes to only one of them.
    ask_all is the share of reads that must ask every shard. They cost work on all of them.
    """
    asked = 1 + ask_all * (shards - 1)
    return writes * write_time / shards + reads * asked * read_time / (shards * copies)


def copies_needed(reads, writes, shards, read_time, write_time, target, ask_all=0):
    """The fewest machines per shard that keep the load at or below target. math.inf if no number is enough."""
    writing = machine_load(0, writes, shards, 1, read_time, write_time)
    reading = machine_load(reads, 0, shards, 1, read_time, write_time, ask_all)
    if writing > target or (writing == target and reading > 0):
        return math.inf
    if reading == 0:
        return 1
    return max(1, math.ceil(reading / (target - writing) - 1e-9))
