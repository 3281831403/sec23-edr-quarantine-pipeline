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

from .ingest import Rejected, bump, normalize_record

FAMILIES = ("image", "zone", "mitre", "severity", "band")
FIELD = {"image": "image", "zone": "zone", "mitre": "mitre", "severity": "severity"}
CONF_BANDS = (40, 70, 90)
HEADER = b"IDX1"

_SHORT = {"image": "i", "zone": "z", "mitre": "m", "severity": "s", "band": "b"}
_LONG = {"i": "image", "z": "zone", "m": "mitre", "s": "severity", "b": "band"}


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
    """Counters keyed by ``(family, value)``."""

    def __init__(self):
        self._stats = {}
        self._n = 0
        self._f = 0
        self._version = 0

    @property
    def version(self):
        """Bump counter for the model state; grows by one per folded record."""
        return self._version

    def add(self, record, meter=None):
        try:
            row = normalize_record(record)
        except Rejected:
            return
        label = row["quarantine"]
        self._n += 1
        self._f += label
        self._version += 1
        for family in FAMILIES:
            bump(meter, "index_ops")
            value = key_of(family, row)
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
        if self._n == 0:
            return 0.15
        rate = self._f / self._n
        return min(0.6, max(0.02, rate))

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats)

    def dump(self, meter=None):
        cells = [[_SHORT[family], value, cell[0], cell[1]]
                 for (family, value), cell in sorted(self._stats.items())]
        payload = {"cells": cells, "n": self._n, "f": self._f}
        return HEADER + json.dumps(payload, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data):
        if data.startswith(HEADER):
            body = data[len(HEADER):]
        elif data.startswith(b"PIP1"):
            body = data[len(b"PIP1"):]
        else:
            raise ValueError("bad index header")
        payload = json.loads(body.decode("utf-8"))
        instance = cls()
        for family, value, n, f in payload.get("cells", []):
            family = _LONG.get(family, family)
            instance._stats[(family, value)] = [int(n), int(f)]
        instance._n = int(payload.get("n", 0))
        instance._f = int(payload.get("f", 0))
        instance._version = instance._n
        return instance
