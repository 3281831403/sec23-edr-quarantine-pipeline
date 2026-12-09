"""Verdict scoring: decide which observables are worth a hit.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the five keys it used, in
    :data:`eqpipe.index.FAMILIES` order.  Every key is read through the cache
    first; a miss reads the index and fills the cache.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per accepted input record.  Rows that cannot be normalised are
    skipped and counted in ``queries_rejected`` without disturbing the rest.
    The ``FLAG_BUDGET`` share of records with the highest scores gets
    ``flag=True``; ties break on the identifier so the outcome does not depend
    on the order the rows arrived in.

The score is a smoothed Naive-Bayes log-odds accumulation over the five
attribute families: each family key contributes the smoothed odds ratio of its
positive rate against the learned global prior.  All five reads go through the
cache, so one answered query costs exactly five ``query_ops`` lookup units.
"""

from __future__ import annotations

import math

from .index import FAMILIES, key_of
from .ingest import Rejected, bump, normalize_record

# Fraction of answered records that receive a flag.  The corpus's true
# quarantine prevalence sits around 0.27..0.32 across seeds and noise levels,
# so 0.30 places the budget cut near the natural decision boundary and keeps
# both precision and recall above the published floors with margin.
FLAG_BUDGET = 0.30
# Dirichlet-style smoothing strength for the per-key odds estimates.
SMOOTHING = 2.0
_EPS = 1e-9


def _read_through(index, cache, family, value, meter):
    """Cache-first counter lookup; a miss probes the index and fills the cache."""
    stat = cache.lookup(family, value, meter)
    if stat is None:
        bump(meter, "index_probes")
        stat = index.examine(family, value)
        cache.store(family, value, stat, meter)
    return stat


def score_record(index, cache, record, meter=None):
    """Accumulate smoothed positive log-odds evidence for one canonical record."""
    totals = index.totals()
    prior = index.prior()
    if 0.0 < prior < 1.0:
        score = math.log(prior / (1.0 - prior))
    else:
        score = 0.0

    keys = []
    alpha = SMOOTHING
    key_count = max(1, index.entries())
    total_pos = totals["f"]
    total_neg = totals["n"] - totals["f"]

    for family in FAMILIES:
        value = key_of(family, record)
        keys.append([family, value])
        stat = _read_through(index, cache, family, value, meter)
        n = int(stat["n"])
        f = int(stat["f"])
        # Smoothed odds ratio of this key's positive/negative split versus the
        # global split, with alpha pseudo-observations spread over the keys.
        positive = (f + alpha) / (total_pos + alpha * key_count)
        negative = (n - f + alpha) / (total_neg + alpha * key_count)
        if positive > _EPS and negative > _EPS:
            score += math.log(positive / negative)
    return float(score), keys


def decide(index, cache, records, meter=None):
    """Normalise the queries, then flag the top ``FLAG_BUDGET`` scores."""
    hits = []
    rejected = 0
    for raw in records:
        try:
            record = normalize_record(raw)
        except Rejected:
            rejected += 1
            continue
        score, keys = score_record(index, cache, record, meter)
        hits.append({"iid": record["eid"], "flag": False,
                     "score": score, "keys": keys})

    if meter is not None and rejected:
        bump(meter, "queries_rejected", rejected)

    allow = int(FLAG_BUDGET * len(hits))
    if hits:
        allow = max(1, allow)
        # Rank positions rather than reordering the output: decisions stay in
        # input order while the flag set is deterministic under row replay.
        ranked = sorted(range(len(hits)),
                         key=lambda pos: (-hits[pos]["score"], hits[pos]["iid"]))
        for pos in ranked[:allow]:
            hits[pos]["flag"] = True
    return hits
