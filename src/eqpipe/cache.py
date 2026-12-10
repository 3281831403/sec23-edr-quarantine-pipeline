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
from collections import OrderedDict

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CHX1"


class Cache:
    """Front store of per-key counters."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = OrderedDict()

    def _fresh(self, key):
        slot = self._items.get(key)
        if slot is None or slot["version"] != self._index.version:
            return None
        return slot

    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        key = (family, value)
        slot = self._fresh(key)
        if slot is None:
            bump(meter, "cache_misses")
            return None
        self._items.move_to_end(key)
        bump(meter, "cache_hits")
        return dict(slot["stat"])

    def store(self, family, value, stat, meter=None):
        key = (family, value)
        self._items[key] = {"stat": {"n": int(stat["n"]), "f": int(stat["f"])},
                            "version": self._index.version}
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def peek(self, family, value):
        slot = self._fresh((family, value))
        return None if slot is None else dict(slot["stat"])

    def clear(self):
        self._items.clear()

    def entries(self):
        return [(family, value, slot["stat"]["n"], slot["stat"]["f"])
                for (family, value), slot in sorted(self._items.items())
                if slot["version"] == self._index.version]

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")
