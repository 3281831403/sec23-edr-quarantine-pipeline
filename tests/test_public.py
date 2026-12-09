"""Public acceptance checks for sec23-edr-quarantine-pipeline.

Every check builds a deterministic corpus from a seed, runs the pipeline over
it and compares the delivered answers with the labels and with the published
budgets.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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

F1_MIN = 0.801
BYTES_MAX = 1424
CACHE_CAPACITY = 64


def test_end_to_end_shape():
    train, test = make_corpus(S_5101, 240, 120)
    out = eqpipe.run(train, test, truth_of(test))
    assert len(out["decisions"]) == len(test), "one decision per query row"
    for hit in out["decisions"]:
        assert {"iid", "flag", "score", "keys"} <= set(hit), "each decision carries its keys"
        assert isinstance(hit["keys"], list) and len(hit["keys"]) == 5
    summary = out["report"]
    for field in eqpipe.report.FIELDS:
        assert field in summary, "summary is missing %s" % field
    assert summary["queries_answered"] == len(test)
    assert 0 < summary["flagged"] < len(test), "the flag column must not be empty or full"
    assert summary["bytes"] == len(out["snapshot"])


def test_quality_and_size_at_small_scale():
    train, test = make_corpus(S_5201, 600, 300)
    out = eqpipe.run(train, test, truth_of(test))
    recall, precision, f1 = quality(out["decisions"], truth_of(test))
    assert f1 >= F1_MIN, "f1 %.4f below %.2f (recall %.3f, precision %.3f)" % (f1, F1_MIN, recall, precision)
    assert out["report"]["bytes"] <= BYTES_MAX, "model snapshot %d bytes above %d" % (out["report"]["bytes"], BYTES_MAX)


def test_cached_counters_agree_with_the_index():
    pipe = eqpipe.Pipeline()
    train, test = make_corpus(S_5202, 600, 200, focus=4)
    pipe.ingest(train)
    pipe.query(test)
    assert pipe.cache.entries(), "the query pass cached nothing"
    assert len(pipe.cache.entries()) <= CACHE_CAPACITY
    more, _ = make_corpus(S_5203, 200, 0)
    pipe.ingest(more)
    pipe.query(test)
    cached = pipe.cache.entries()
    assert cached, "the query pass cached nothing"
    assert len(cached) <= CACHE_CAPACITY
    for family, value, n, f in cached:
        stat = pipe.index.examine(family, value)
        assert (n, f) == (stat["n"], stat["f"]), "cached counters for %s=%s disagree with the index" % (family, value)


def test_malformed_rows_leave_no_state():
    pipe = eqpipe.Pipeline()
    bad = malformed_rows(120)
    result = pipe.ingest(bad)
    assert result["rejected"] == len(bad), "every malformed row must be refused"
    assert result["accepted"] == 0
    assert pipe.index.entries() == 0, "refused rows must not enter the model"
    train, _ = make_corpus(S_5205, 60, 0)
    result = pipe.ingest(train)
    assert result["accepted"] == len(train)
    assert pipe.index.entries() > 0
    assert pipe.metrics().get("rejected", 0) == len(bad)


def test_row_order_does_not_change_the_model():
    train, test = make_corpus(S_5205, 300, 100)
    truth = truth_of(test)
    first = eqpipe.run(train, test, truth)
    second = eqpipe.run(list(reversed(train)), test, truth)
    assert first["snapshot"] == second["snapshot"], "the stored model depends on row order"
    assert ({hit["iid"]: hit["flag"] for hit in first["decisions"]}
            == {hit["iid"]: hit["flag"] for hit in second["decisions"]})
