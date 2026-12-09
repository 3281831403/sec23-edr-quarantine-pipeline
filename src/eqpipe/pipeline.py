"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch and folds the accepted observations into the index.

``Pipeline.query(rows) -> [hit, ...]``
    Normalises the query rows, drops the malformed ones and returns one decision
    per accepted query.

``Pipeline.snapshot() -> bytes``
    One deterministic byte string for the whole model state.

``Pipeline.metrics() -> dict``
    Counter mapping, including the current number of index entries.

``Pipeline.report(truth=None) -> dict``
    :func:`eqpipe.report.build` over the last decisions, plus ``bytes``.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot",
"bytes"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

import json

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module

HEADER = b"PIP1"


class Pipeline:
    """Model state for one corpus."""

    def __init__(self):
        self._index = index_module.Index()
        self._cache = cache_module.Cache(self._index)
        self._meter = {}
        self._hits = []

    @property
    def index(self):
        return self._index

    @property
    def cache(self):
        return self._cache

    def ingest(self, rows):
        rows = list(rows)
        for raw in rows:
            try:
                ingest.normalize_record(raw, self._meter)
            except ingest.Rejected:
                pass
        batch = ingest.ingest_batch(rows, self._meter)
        for raw in rows:
            self._index.add(raw, self._meter)
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(batch["accepted"]))
        return {"accepted": len(batch["accepted"]), "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        self._hits = query_module.decide(self._index, self._cache, rows, self._meter)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_answered", len(rows))
        return self._hits

    def metrics(self):
        return dict(self._meter)

    def snapshot(self):
        payload = {"records": self._index.records,
                   "cache": self._cache.entries()}
        return HEADER + json.dumps(payload, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    def report(self, truth=None):
        return report_module.build(self._hits, truth, self._meter)


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    summary = report_module.build(hits, truth, pipe.metrics())
    return {"decisions": hits, "report": summary, "snapshot": pipe.snapshot()}
