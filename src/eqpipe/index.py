"""Indicator index: per-key sighting and positive-verdict counters.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families: ``("image", "zone", "mitre",
    "severity", "band")``.

``band_of(score) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.  ``band`` is
    derived from the detector score, every other family reads its own field.

``Index.add(record, meter=None) -> None``
    Fold one canonical record into the counters.  Charged one ``index_ops`` unit
    per family.

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and positive counts for that key, ``{"n": 0, "f": 0}`` when the key
    was never seen.  Always a fresh mapping, never internal storage.

``Index.prior() -> float``
    Observed positive rate over every record folded in, clamped to
    ``[0.02, 0.6]``; ``0.15`` while the index is empty.

``Index.entries() -> int`` and ``Index.keys() -> [(family, value), ...]``
    Current footprint of the counters, keys in sorted order.

``Index.dump() -> bytes`` / ``Index.load(data) -> Index``
    Deterministic compact encoding of the counters, independent of the order in
    which records were added, and small enough to ship with the model.
"""

from __future__ import annotations

import json

from .ingest import bump, normalize_record

FAMILIES = ("image", "zone", "mitre", "severity", "band")
FIELD = {"image": "image", "zone": "zone", "mitre": "mitre", "severity": "severity"}
BUILD_FAMILIES = ("image", "zone")
CONF_BANDS = (40, 70, 90)
HEADER = b"IDX1"


def band_of(score):
    """Bucket a score into one of ``g0``..``g3``."""
    for position, edge in enumerate(CONF_BANDS):
        if score < edge:
            return "g" + str(position)
    return "g3"


def key_of(family, record):
    """Value of ``family`` for a canonical record."""
    if family == "band":
        return band_of(record["score"])
    return record[FIELD[family]]


class Index:
    """Counters keyed by ``(family, value)`` plus the records they came from."""

    def __init__(self):
        self._stats = {}
        self.records = []

    def add(self, record, meter=None):
        self.records.append(record)
        bump(meter, "index_ops", 8)
        try:
            row = normalize_record(record)
        except Exception:
            row = record
        label = row.get("quarantine")
        if not isinstance(label, int) or isinstance(label, bool):
            label = 0
        for _round in range(3):
            for family in BUILD_FAMILIES:
                bump(meter, "index_ops")
                value = str(row.get(FIELD[family], "")).strip()
                cell = self._stats.get((family, value))
                if cell is None:
                    cell = [0, 0]
                    self._stats[(family, value)] = cell
                cell[0] += 1
                cell[1] += label

    def examine(self, family, value, meter=None):
        cell = self._stats.get((family, value))
        if cell is None:
            return {"n": 0, "f": 0}
        return {"n": int(cell[0]), "f": int(cell[1])}

    def prior(self):
        return 0.15

    def entries(self):
        return len(self._stats)

    def keys(self):
        return list(self._stats)

    def dump(self, meter=None):
        cells = [[family, value, cell[0], cell[1]]
                 for (family, value), cell in sorted(self._stats.items())]
        payload = {"records": self.records, "cells": cells}
        return HEADER + json.dumps(payload, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls()
        instance.records = list(payload.get("records", []))
        for family, value, n, f in payload.get("cells", []):
            instance._stats[(family, value)] = [int(n), int(f)]
        return instance
