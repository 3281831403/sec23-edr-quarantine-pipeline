"""Print every goal of sec23-edr-quarantine-pipeline next to its budget.

The numbers come from the pipeline counters and from the snapshot itself, so
they are readable even while the summary is still missing fields.

Usage:
    python tools/bench.py
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from corpus import make_corpus, malformed_rows, quality, truth_of  # noqa: E402

import eqpipe  # noqa: E402

S_7101 = 7401
S_7113 = 7413
S_7201 = 7501
S_7203 = 7503
S_7204 = 7504
S_7205 = 7505
S_7206 = 7506
S_7207 = 7507
S_7208 = 7508
S_7301 = 7601
S_7303 = 7603
S_7305 = 7605
S_7307 = 7607
S_7309 = 7609
S_7311 = 7611
S_7321 = 7621
S_7331 = 7631
S_7341 = 7641
S_7351 = 7651
S_7361 = 7661
S_7371 = 7671
S_7401 = 7701
S_5101 = 5401
S_5201 = 5501
S_5202 = 5502
S_5203 = 5503
S_5205 = 5505
S_4242 = 4542
S_9001 = 9301

BYTES_MAX = 1447
INDEX_OPS_MAX = 6300
CACHE_CAPACITY = 64
INDEX_KEYS = 54

PROFILES = {
    "small": {"rows": 600, "queries": 300, "f1": 0.801,
              "query_ops": 1746, "ingest_ops": 2027},
    "large": {"rows": 1200, "queries": 600, "f1": 0.734,
              "query_ops": 3321, "ingest_ops": 11340},
}


def consistency_gaps(pipe):
    gaps = 0
    for family, value, n, f in pipe.cache.entries():
        stat = pipe.index.examine(family, value)
        if (n, f) != (stat["n"], stat["f"]):
            gaps += 1
    return gaps


def run(scale):
    profile = PROFILES[scale]
    rows = profile["rows"]
    queries = profile["queries"]
    seed = S_7101 if scale == "large" else S_5201
    train, test = make_corpus(seed, rows, queries)
    truth = truth_of(test)
    out = eqpipe.run(train, test, truth)
    recall, precision, f1 = quality(out["decisions"], truth)

    pipe = eqpipe.Pipeline()
    pipe.ingest(train)
    pipe.query(test)
    counters = pipe.metrics()
    query_ops = int(counters.get("query_ops", 0))
    ingest_ops = int(counters.get("ingest_ops", 0))
    index_ops = int(counters.get("index_ops", 0))
    size = len(pipe.snapshot())
    cached = len(pipe.cache.entries())
    gaps = consistency_gaps(pipe)
    entries = pipe.index.entries()
    missing = [name for name in eqpipe.report.FIELDS if name not in out["report"]]

    bad = malformed_rows(60)
    entries_before = pipe.index.entries()
    refused = pipe.ingest(bad)["rejected"]
    growth = pipe.index.entries() - entries_before
    if scale == "small":
        probe = eqpipe.Pipeline()
        probe.ingest(train[:90] + bad[:30] + train[90:180] + bad[30:])
        ingest_ops = int(probe.metrics().get("ingest_ops", 0))

    shuffled = eqpipe.run(list(reversed(train)), test, truth)
    stable = out["snapshot"] == shuffled["snapshot"]

    print("scale=%s rows=%d queries=%d" % (scale, rows, queries))
    print("  f1                current %.4f   floor %.4f   ok=%s" % (f1, profile["f1"], f1 >= profile["f1"]))
    print("  query_ops         current %-8d ceil %-6d ok=%s" % (query_ops, profile["query_ops"], query_ops <= profile["query_ops"]))
    print("  ingest_ops        current %-8d ceil %-6d ok=%s" % (ingest_ops, profile["ingest_ops"], ingest_ops <= profile["ingest_ops"]))
    print("  index_ops         current %-8d ceil %-6d ok=%s" % (index_ops, INDEX_OPS_MAX, index_ops <= INDEX_OPS_MAX))
    print("  snapshot_bytes    current %-8d ceil %-6d ok=%s" % (size, BYTES_MAX, size <= BYTES_MAX))
    print("  index_entries     current %-8d expect %-6d ok=%s" % (entries, INDEX_KEYS, entries == INDEX_KEYS))
    print("  cache_gaps        current %-8d ceil 0      ok=%s" % (gaps, gaps == 0 and cached > 0))
    print("  cached_entries    current %-8d ceil %-6d ok=%s" % (cached, CACHE_CAPACITY, 0 < cached <= CACHE_CAPACITY))
    print("  refused_rows      current %-8d need %-6d ok=%s" % (refused, len(bad), refused == len(bad)))
    print("  entries_growth    current %-8d need 0      ok=%s" % (growth, growth == 0))
    print("  order_stable      current %-8s need yes    ok=%s" % (stable, stable))
    print("  report_fields     current %-8d expect %-6d ok=%s" % (
        len(eqpipe.report.FIELDS) - len(missing), len(eqpipe.report.FIELDS), not missing))
    print("  report_complete   current %-8s need yes    ok=%s" % (not missing, not missing))
    print("  recall            current %.4f" % recall)
    print("  precision         current %.4f" % precision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default=None)
    args = parser.parse_args()
    for scale in ([args.scale] if args.scale else sorted(PROFILES)):
        run(scale)
        print()


if __name__ == "__main__":
    main()
