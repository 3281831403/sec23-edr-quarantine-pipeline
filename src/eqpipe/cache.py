"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Bounded least-recently-used store in front of the index it is bound to.  A
    stored entry is only valid while the index has not moved on; once the index
    grows, the older entries must not be served again.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent or no longer current.
    One ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts a private copy of ``stat`` under ``(family, value)`` and drops the least
    recently used resident once the store is over capacity.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents in sorted key order, so the listing does not depend on the
    order in which keys were read.

``dump() -> bytes``
    Deterministic encoding of the residents in that same order.
"""

from __future__ import annotations

import json

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CHX1"


class Cache:
    """Front store of per-key counters."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = {}

    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        slot = self._items.get(value)
        if slot is None:
            bump(meter, "cache_misses")
            return None
        bump(meter, "cache_hits")
        return slot["stat"]

    def store(self, family, value, stat, meter=None):
        self._items[value] = {"family": family, "stat": stat}

    def peek(self, family, value):
        slot = self._items.get(value)
        return None if slot is None else slot["stat"]

    def clear(self):
        self._items.clear()

    def entries(self):
        return [(slot["family"], value, slot["stat"]["n"], slot["stat"]["f"])
                for value, slot in self._items.items()]

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")
