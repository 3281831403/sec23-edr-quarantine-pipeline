"""Deterministic endpoint event rows corpus used by the public checks.

The corpus is generated from a seed only, so every check that names the same
seed and sizes sees exactly the same rows.
"""

import random

ZONES = ("endpoint", "server", "kiosk", "vdi", "laptop", "gateway")
MITRE = ("T1055", "T1059", "T1105", "T1547")
SEVERITIES = ("LOW", "MED", "HIGH", "CRIT")
WATCH2 = frozenset({"server", "vdi"})
SEVERE3 = frozenset({"T1055", "T1059"})
RISKY4 = frozenset({"HIGH", "CRIT"})
BAND_EDGES = (40, 70, 90)
SCORES = (12, 33, 55, 78, 93, 99)
VALUES = ("tool00.exe", "tool01.exe", "tool02.exe", "tool03.exe", "tool04.exe", "tool05.exe", "tool06.exe", "tool07.exe", "tool08.exe", "tool09.exe", "tool10.exe", "tool11.exe", "tool12.exe", "tool13.exe", "tool14.exe", "tool15.exe", "tool16.exe", "tool17.exe", "tool18.exe", "tool19.exe", "tool20.exe", "tool21.exe", "tool22.exe", "tool23.exe", "tool24.exe", "tool25.exe", "tool26.exe", "tool27.exe", "tool28.exe", "tool29.exe", "tool30.exe", "tool31.exe", "tool32.exe", "tool33.exe", "tool34.exe", "tool35.exe")


def band_of(score):
    for position, edge in enumerate(BAND_EDGES):
        if score < edge:
            return "g" + str(position)
    return "g3"


def _row(rnd, position, values, watched, dirty, noise):
    value = values[position % len(values)]
    second = rnd.choice(ZONES)
    third = rnd.choice(MITRE)
    fourth = rnd.choice(SEVERITIES)
    score = rnd.choice(SCORES)
    points = (
        int(second in WATCH2)
        + int(third in SEVERE3)
        + int(fourth in RISKY4)
        + int(band_of(score) == "g3")
        + int(watched[value])
    )
    label = 1 if points >= 3 else 0
    if rnd.random() < noise:
        label ^= 1
    value_raw = value.upper() if rnd.random() < dirty else value
    second_raw = " " + second.upper() + " " if rnd.random() < dirty else second
    third_raw = third.lower() if rnd.random() < dirty else third
    fourth_raw = fourth.upper() if rnd.random() < dirty else fourth
    return {
        "eid": "%s%05d" % ("e", position),
        "at": 1_700_000_000 + position,
        "image": value_raw,
        "zone": second_raw,
        "mitre": third_raw,
        "severity": fourth_raw,
        "score": score,
        "quarantine": label,
    }


def make_corpus(seed, rows, queries, dirty=0.3, noise=0.03, focus=None):
    """Return ``(training_rows, query_rows)`` for one seed.

    ``focus`` limits the query rows to the first ``focus`` tokens, which
    produces a warm, repetitive query stream.
    """
    rnd = random.Random(seed)
    values = VALUES
    watched = {value: position % 4 == 0 for position, value in enumerate(values)}
    train = [_row(rnd, position, values, watched, dirty, noise) for position in range(rows)]
    query_values = values[:focus] if focus else values
    test = [_row(rnd, position + rows, query_values, watched, dirty, noise)
            for position in range(queries)]
    return train, test


def truth_of(rows):
    return {row["eid"]: row["quarantine"] for row in rows}


def quality(decisions, truth):
    """Return ``(recall, precision, f1)`` of the flag column."""
    tp = fp = fn = 0
    for hit in decisions:
        wanted = truth.get(hit["iid"], 0)
        if hit["flag"] and wanted:
            tp += 1
        elif hit["flag"]:
            fp += 1
        elif wanted:
            fn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    return recall, precision, f1


def malformed_rows(count, seed=9001):
    """Rows that a strict reader must refuse."""
    out = []
    for position in range(count):
        kind = position % 6
        row = {
            "eid": "m%05d" % position,
            "at": 1_700_000_000 + position,
            "image": "i%03d" % (position % 20),
            "zone": "endpoint",
            "mitre": "T1055",
            "severity": "LOW",
            "score": 88,
            "quarantine": 1,
        }
        if kind == 0:
            del row["image"]
        elif kind == 1:
            row["mitre"] = "T9999"
        elif kind == 2:
            row["score"] = -5
        elif kind == 3:
            row["quarantine"] = "yes"
        elif kind == 4:
            row["severity"] = "CRITICAL"
        else:
            row["at"] = 0
        out.append(row)
    return out
