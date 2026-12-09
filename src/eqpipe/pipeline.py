"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch and folds the accepted observations into the index.
    Refused rows never touch the index or the snapshot.

``Pipeline.query(rows) -> [hit, ...]``
    Normalises the query rows, drops the malformed ones and returns one
    decision per accepted query (input order preserved).

``Pipeline.snapshot() -> bytes``
    One deterministic byte string for the whole model state: the ``PIP1``
    magic followed by the index's compact order-independent counter body.

``Pipeline.load(data) -> Pipeline``
    Inverse of :meth:`snapshot`; the restored index has identical counters and
    re-serialises to the exact same bytes.

``Pipeline.metrics() -> dict``
    Counter mapping, including the current number of index entries.

``Pipeline.report(truth=None) -> dict``
    :func:`eqpipe.report.build` over the last decisions, plus ``bytes``.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot",
"bytes"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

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
        ingest.bump(self._meter, "rows_seen", len(rows))
        batch = ingest.ingest_batch(rows, self._meter)
        for record in batch["accepted"]:
            self._index.add(record, self._meter)
        ingest.bump(self._meter, "accepted", len(batch["accepted"]))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(batch["accepted"]),
                "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        ingest.bump(self._meter, "queries_seen", len(rows))
        self._hits = query_module.decide(
            self._index, self._cache, rows, self._meter)
        ingest.bump(self._meter, "queries_answered", len(self._hits))
        return self._hits

    def metrics(self):
        meter = dict(self._meter)
        meter["entries"] = self._index.entries()
        return meter

    def snapshot(self):
        return HEADER + self._index.encode_body()

    @classmethod
    def load(cls, data):
        """Restore a pipeline from :meth:`snapshot` bytes."""
        if not data.startswith(HEADER):
            raise ValueError("bad pipeline header")
        pipe = cls()
        pipe._index = index_module.Index.from_body(data[len(HEADER):])
        pipe._cache = cache_module.Cache(pipe._index)
        return pipe

    # Descriptive aliases for callers that prefer an explicit name.
    load_snapshot = load
    from_snapshot = load
    loads = load

    def report(self, truth=None):
        summary = report_module.build(self._hits, truth, self.metrics())
        summary["bytes"] = len(self.snapshot())
        return summary


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    snapshot = pipe.snapshot()
    summary = report_module.build(hits, truth, pipe.metrics())
    summary["bytes"] = len(snapshot)
    return {"decisions": hits, "report": summary,
            "snapshot": snapshot, "bytes": len(snapshot)}
