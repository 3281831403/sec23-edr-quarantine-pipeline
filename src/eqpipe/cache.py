"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Bounded least-recently-used store in front of the index it is bound to.  A
    stored entry is only valid while the index has not moved on; once the index
    grows, the older entries are treated as stale and are never served again.
    Capacity is always at least one: ``capacity=0`` (or a negative value) is
    clamped to a single resident, so a zero/one capacity still keeps one entry.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent or no longer current.
    One ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts a private copy of ``stat`` under ``(family, value)`` and drops the
    least recently used resident once the store is over capacity.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents in sorted key order, so the listing does not depend on the
    order in which keys were read.

``dump() -> bytes``
    Deterministic encoding of the current residents in that same order.
"""

from __future__ import annotations

import json

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CHX1"


class Cache:
    """Front store of per-key counters, versioned against the bound index."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = {}
        self._tick = 0

    def _generation(self):
        totals = getattr(self._index, "totals", None)
        if callable(totals):
            return int(totals()["n"])
        return int(getattr(self._index, "_total_n", 0))

    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        key = (family, value)
        slot = self._items.get(key)
        if slot is None or slot["gen"] != self._generation():
            if slot is not None:
                # The index moved on: drop the stale resident.
                del self._items[key]
            bump(meter, "cache_misses")
            return None
        self._tick += 1
        slot["used"] = self._tick
        bump(meter, "cache_hits")
        return dict(slot["stat"])

    def store(self, family, value, stat, meter=None):
        key = (family, value)
        self._tick += 1
        self._items[key] = {
            "gen": self._generation(),
            "used": self._tick,
            "stat": {"n": int(stat["n"]), "f": int(stat["f"])},
        }
        while len(self._items) > self._capacity:
            oldest_key = min(self._items, key=lambda item: self._items[item]["used"])
            del self._items[oldest_key]

    def peek(self, family, value):
        slot = self._items.get((family, value))
        if slot is None or slot["gen"] != self._generation():
            return None
        return dict(slot["stat"])

    def clear(self):
        self._items.clear()

    def entries(self):
        generation = self._generation()
        rows = []
        for (family, value), slot in self._items.items():
            if slot["gen"] == generation:
                rows.append((family, value, slot["stat"]["n"], slot["stat"]["f"]))
        return sorted(rows)

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data, index, capacity=DEFAULT_CAPACITY):
        if not data.startswith(HEADER):
            raise ValueError("bad cache header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls(index, capacity=capacity)
        generation = instance._generation()
        for family, value, n, f in payload:
            instance._tick += 1
            instance._items[(family, value)] = {
                "gen": generation,
                "used": instance._tick,
                "stat": {"n": int(n), "f": int(f)},
            }
        return instance
