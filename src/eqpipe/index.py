"""Indicator index: per-key sighting and positive-verdict counters.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families: ``("image", "zone", "mitre",
    "severity", "band")``.  Decision keys are emitted in this order.

``band_of(score) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.  ``band`` is
    derived from the detector score, every other family reads its own field.

``Index.add(record, meter=None) -> None``
    Fold one canonical record into the counters.  Charged one ``index_ops``
    unit per family (five in total).  Addition is commutative: the resulting
    counters do not depend on the order records were folded in.

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and positive counts for that key, ``{"n": 0, "f": 0}`` when the
    key was never seen.  Always a fresh mapping, never internal storage.

``Index.totals() -> {"n": int, "f": int}``
    Sighting and positive counts over every record folded in.

``Index.prior() -> float``
    Observed positive rate over every record folded in, clamped to
    ``[0.02, 0.6]``; ``0.15`` while the index is empty.

``Index.entries() -> int`` and ``Index.keys() -> [(family, value), ...]``
    Current footprint of the counters, keys in sorted order.

``Index.dump() -> bytes`` / ``Index.load(data) -> Index``
    Deterministic compact LEB128 encoding of the counters, independent of the
    order in which records were added, and small enough to ship with the model.
    The body shared with :meth:`encode_body` is also the payload of the
    :data:`eqpipe.pipeline.HEADER` snapshot.
"""

from __future__ import annotations

from .ingest import bump

FAMILIES = ("image", "zone", "mitre", "severity", "band")
FIELD = {"image": "image", "zone": "zone", "mitre": "mitre", "severity": "severity"}
CONF_BANDS = (40, 70, 90)
HEADER = b"IDX1"
PRIOR_EMPTY = 0.15
PRIOR_LOW = 0.02
PRIOR_HIGH = 0.6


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


def _encode_varint(number):
    """Unsigned LEB128 varint."""
    parts = bytearray()
    while number >= 0x80:
        parts.append((number & 0x7F) | 0x80)
        number >>= 7
    parts.append(number)
    return bytes(parts)


def _decode_varint(buf, pos):
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


class Index:
    """Counters keyed by ``(family, value)`` plus the folded record totals."""

    def __init__(self):
        self._stats = {}
        self._total_n = 0
        self._total_f = 0
        # Canonical observations kept for provenance / callers that inspect the
        # cohort; they are intentionally never part of the compact snapshot.
        self.records = []

    def add(self, record, meter=None):
        label = record.get("quarantine")
        if not isinstance(label, int) or isinstance(label, bool):
            label = 0
        self.records.append(record)
        self._total_n += 1
        self._total_f += label
        for family in FAMILIES:
            bump(meter, "index_ops")
            value = key_of(family, record)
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

    def totals(self):
        """Aggregate folded-record counts (not the sum over family cells)."""
        return {"n": int(self._total_n), "f": int(self._total_f)}

    def prior(self):
        if self._total_n == 0:
            return PRIOR_EMPTY
        rate = self._total_f / self._total_n
        return min(PRIOR_HIGH, max(PRIOR_LOW, rate))

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats)

    def cell_records(self):
        """Deterministic ``[(family, value, n, f), ...]`` listing."""
        return [(family, value, cell[0], cell[1])
                for (family, value), cell in sorted(self._stats.items())]

    def encode_body(self):
        """Compact, order-independent binary body of totals and cells.

        Families are emitted in :data:`FAMILIES` order and each family's values
        are sorted lexicographically, so the bytes never depend on insertion or
        replay order.
        """
        parts = [_encode_varint(self._total_n), _encode_varint(self._total_f)]
        grouped = {family: [] for family in FAMILIES}
        for (family, value), cell in self._stats.items():
            grouped[family].append((value, int(cell[0]), int(cell[1])))
        for family in FAMILIES:
            rows = sorted(grouped[family])
            parts.append(_encode_varint(len(rows)))
            for value, n, f in rows:
                token = value.encode("utf-8")
                parts.append(_encode_varint(len(token)))
                parts.append(token)
                parts.append(_encode_varint(n))
                parts.append(_encode_varint(f))
        return b"".join(parts)

    def dump(self, meter=None):
        return HEADER + self.encode_body()

    @classmethod
    def from_body(cls, body):
        """Inverse of :meth:`encode_body`."""
        instance = cls()
        buf = bytes(body)
        pos = 0
        instance._total_n, pos = _decode_varint(buf, pos)
        instance._total_f, pos = _decode_varint(buf, pos)
        for family in FAMILIES:
            count, pos = _decode_varint(buf, pos)
            for _ in range(count):
                length, pos = _decode_varint(buf, pos)
                value = buf[pos:pos + length].decode("utf-8")
                pos += length
                n, pos = _decode_varint(buf, pos)
                f, pos = _decode_varint(buf, pos)
                instance._stats[(family, value)] = [int(n), int(f)]
        if pos != len(buf):
            raise ValueError("trailing index bytes")
        return instance

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        return cls.from_body(data[len(HEADER):])
