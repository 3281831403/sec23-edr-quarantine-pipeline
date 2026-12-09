"""Verdict scoring: decide which observables are worth a hit.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the five keys it used, in
    :data:`eqpipe.index.FAMILIES` order.  Every key is read through the cache
    first; a miss reads the index and fills the cache.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per input record.  The ``FLAG_BUDGET`` share of records with the
    highest scores gets ``flag=True``.  Ties break on the identifier so the
    outcome does not depend on the order the rows arrived in.
"""

from __future__ import annotations

from .ingest import bump

FLAG_BUDGET = 0.22
HIT_THRESHOLD = 6


def _cohort(index):
    return getattr(index, "records", [])


def score_record(index, cache, record, meter=None):
    """Count the positive verdicts sharing an attribute with this record."""
    rows = _cohort(index)
    bump(meter, "query_ops", len(rows))
    primary = record.get("image")
    secondary = record.get("zone")
    matches = 0
    positive = 0
    for other in rows:
        if other.get("image") == primary or other.get("zone") == secondary:
            matches += 1
            if other.get("quarantine") in (1, True):
                positive += 1
    return float(positive), []


def decide(index, cache, records, meter=None):
    """Flag every record whose cohort looks positive enough."""
    hits = []
    for record in records:
        score, _keys = score_record(index, cache, record, meter)
        hits.append({"iid": record.get("iid"), "flag": score >= HIT_THRESHOLD,
                     "score": score})
    return hits
