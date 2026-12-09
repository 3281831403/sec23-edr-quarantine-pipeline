"""Intake: turn raw endpoint event rows into canonical observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: ``eid`` (str), ``at`` (int
    seconds), ``image`` (str, lower case executable token), ``zone`` (str, lower
    case code), ``mitre`` (str, upper case code), ``severity`` (str, upper case
    code), ``score`` (int 0..100), ``quarantine`` (int 0/1).  ``ZONES``,
    ``MITRE`` and ``SEVERITIES`` are the accepted code sets.

``normalize_record(raw, meter=None) -> dict``
    Returns a fresh mapping with exactly the keys in :data:`SCHEMA`, every value
    in canonical form.  Raises :class:`Rejected` for anything that is not a well
    formed observation.  One ``ingest_ops`` unit is charged per schema field
    that is visited, so a refused row pays for the fields up to the one that
    failed.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row once.  A row whose ``eid`` already appeared earlier
    in the same batch is refused as ``duplicate:eid``.
"""

from __future__ import annotations

SCHEMA = ("eid", "at", "image", "zone", "mitre", "severity", "score", "quarantine")
ZONES = frozenset({"endpoint", "server", "kiosk", "vdi", "laptop", "gateway"})
MITRE = frozenset({"T1055", "T1059", "T1105", "T1547"})
SEVERITIES = frozenset({"LOW", "MED", "HIGH", "CRIT"})
MAX_SCORE = 100
MAX_TIME = 4_102_444_800
MAX_TEXT = 64


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def _is_int(value):
    """Booleans are not accepted as integer fields even though ``bool`` is an int."""
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and return its canonical form.

    Every schema field costs one ``ingest_ops`` unit when the meter is given.
    Domain rules (code sets, ranges, enum values) are enforced while the field
    is visited, and every failure raises :class:`Rejected` with a stable
    ``missing:<field>`` / ``bad:<field>`` reason.
    """
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops")
        raise Rejected("not-a-mapping")

    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        value = raw[name]

        if name == "eid":
            if not isinstance(value, str):
                raise Rejected("bad:eid")
            value = value.strip()
            if not value or len(value) > MAX_TEXT:
                raise Rejected("bad:eid")
        elif name == "at":
            if not _is_int(value) or not (0 < value <= MAX_TIME):
                raise Rejected("bad:at")
        elif name == "image":
            if not isinstance(value, str):
                raise Rejected("bad:image")
            value = value.strip().lower()
            if not value or len(value) > MAX_TEXT:
                raise Rejected("bad:image")
        elif name == "zone":
            if not isinstance(value, str):
                raise Rejected("bad:zone")
            value = value.strip().lower()
            if not value or len(value) > MAX_TEXT or value not in ZONES:
                raise Rejected("bad:zone")
        elif name == "mitre":
            if not isinstance(value, str):
                raise Rejected("bad:mitre")
            value = value.strip().upper()
            if not value or len(value) > MAX_TEXT or value not in MITRE:
                raise Rejected("bad:mitre")
        elif name == "severity":
            if not isinstance(value, str):
                raise Rejected("bad:severity")
            value = value.strip().upper()
            if not value or len(value) > MAX_TEXT or value not in SEVERITIES:
                raise Rejected("bad:severity")
        elif name == "score":
            if not _is_int(value) or not (0 <= value <= MAX_SCORE):
                raise Rejected("bad:score")
        elif name == "quarantine":
            if not _is_int(value) or value not in (0, 1):
                raise Rejected("bad:quarantine")

        out[name] = value
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse.

    Duplicate ``eid`` values inside the same batch are refused after the row
    itself normalised successfully (``duplicate:eid``); earlier values are never
    overwritten because refused rows never reach the index.
    """
    accepted = []
    rejected = []
    seen_eids = set()
    for position, raw in enumerate(rows):
        try:
            record = normalize_record(raw, meter)
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
            continue
        eid = record["eid"]
        if eid in seen_eids:
            bump(meter, "ingest_ops")
            rejected.append({"index": position, "reason": "duplicate:eid"})
            continue
        seen_eids.add(eid)
        accepted.append(record)
    return {"accepted": accepted, "rejected": rejected}
