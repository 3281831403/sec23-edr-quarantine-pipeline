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
    formed observation.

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
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value, name):
    if not isinstance(value, str):
        raise Rejected("bad:" + name)
    value = value.strip()
    if not value or len(value) > MAX_TEXT:
        raise Rejected("bad:" + name)
    return value


def _canonical(name, value):
    """Canonical form of one field, or :class:`Rejected`."""
    if name == "eid":
        return _text(value, name)
    if name == "at":
        if not _is_int(value) or not 1 <= value <= MAX_TIME:
            raise Rejected("bad:at")
        return value
    if name == "image":
        return _text(value, name).lower()
    if name == "zone":
        value = _text(value, name).lower()
        if value not in ZONES:
            raise Rejected("bad:zone")
        return value
    if name == "mitre":
        value = _text(value, name).upper()
        if value not in MITRE:
            raise Rejected("bad:mitre")
        return value
    if name == "severity":
        value = _text(value, name).upper()
        if value not in SEVERITIES:
            raise Rejected("bad:severity")
        return value
    if name == "score":
        if not _is_int(value) or not 0 <= value <= MAX_SCORE:
            raise Rejected("bad:score")
        return value
    if name == "quarantine":
        if not _is_int(value) or value not in (0, 1):
            raise Rejected("bad:quarantine")
        return value
    raise Rejected("bad:" + name)


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and copy its fields through."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops", len(SCHEMA))
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        out[name] = _canonical(name, raw[name])
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse."""
    accepted = []
    rejected = []
    seen = set()
    for position, raw in enumerate(rows):
        try:
            record = normalize_record(raw, meter)
            if record["eid"] in seen:
                raise Rejected("duplicate:eid")
            seen.add(record["eid"])
            accepted.append(record)
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
    return {"accepted": accepted, "rejected": rejected}
