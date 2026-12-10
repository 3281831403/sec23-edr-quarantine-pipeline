"""Verdict scoring: decide which observables are worth a hit.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the five keys it used, in
    :data:`eqpipe.index.FAMILIES` order.  Every key is read through the cache
    first; a miss reads the index and fills the cache.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per accepted input record; malformed rows are dropped.  Records
    whose modelled quarantine probability reaches ``FLAG_THRESHOLD`` get
    ``flag=True``.  The outcome depends only on the model state, so replaying
    the same rows in any order yields the same decisions.

Model
-----
The index keeps one ``(n, f)`` counter per ``(family, value)`` key.  From those
counters the scorer fits a small structured model once per index version:

* each value is soft-assigned a responsibility of being a "risky" value of its
  family (two-cluster fit over the per-key positive rates), and
* the probability of a positive verdict given the number of risky attributes
  is recovered by a regularised least-squares fit over all keys, projected to
  be monotone.

A record's score is the expected quarantine probability under that model.
"""

from __future__ import annotations

import math

from .index import FAMILIES, key_of
from .ingest import Rejected, bump, normalize_record

FLAG_THRESHOLD = 0.5
_SMOOTH = 2.0
_VARIANCE_INFLATION = 2.0
_MIN_SEPARATION = 0.05
_CENTER_BLEND = 0.5
_FIT_ROUNDS = 3
_RIDGE = 1.0


def _convolve(probabilities):
    """Distribution of a sum of independent Bernoulli variables."""
    dist = [1.0]
    for q in probabilities:
        nxt = [0.0] * (len(dist) + 1)
        for position, prob in enumerate(dist):
            nxt[position] += prob * (1.0 - q)
            nxt[position + 1] += prob * q
        dist = nxt
    return dist


def _isotonic(values):
    """Project ``values`` onto the nondecreasing cone (pool adjacent violators)."""
    blocks = [[position, position + 1, float(value), 1.0]
              for position, value in enumerate(values)]
    index = 0
    while index < len(blocks) - 1:
        if blocks[index][2] > blocks[index + 1][2] + 1e-12:
            weight = blocks[index][3] + blocks[index + 1][3]
            merged = (blocks[index][2] * blocks[index][3]
                      + blocks[index + 1][2] * blocks[index + 1][3]) / weight
            blocks[index:index + 2] = [[blocks[index][0], blocks[index + 1][1],
                                        merged, weight]]
            if index:
                index -= 1
        else:
            index += 1
    out = [0.0] * len(values)
    for start, end, value, _weight in blocks:
        for position in range(start, end):
            out[position] = value
    return out


def _two_means(rates):
    """Cluster centres of the per-key rates, low cluster first."""
    low, high = min(rates), max(rates)
    for _ in range(100):
        lower = [rate for rate in rates if abs(rate - low) <= abs(rate - high)]
        upper = [rate for rate in rates if abs(rate - low) > abs(rate - high)]
        if not lower or not upper:
            break
        new_low, new_high = sum(lower) / len(lower), sum(upper) / len(upper)
        if abs(new_low - low) < 1e-12 and abs(new_high - high) < 1e-12:
            break
        low, high = new_low, new_high
    return min(low, high), max(low, high)


def _solve(matrix, vector):
    """Solve a small dense linear system by Gauss-Jordan elimination."""
    size = len(vector)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(matrix[row][col]))
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        vector[col], vector[pivot] = vector[pivot], vector[col]
        diag = matrix[col][col]
        if abs(diag) < 1e-12:
            continue
        for row in range(size):
            if row == col:
                continue
            factor = matrix[row][col] / diag
            for cc in range(size):
                matrix[row][cc] -= factor * matrix[col][cc]
            vector[row] -= factor * vector[col]
    return [vector[i] / matrix[i][i] if abs(matrix[i][i]) > 1e-12 else 0.0
            for i in range(size)]


def _fit_model(cells, prior):
    """Fit responsibilities and the per-count verdict curve from the counters.

    ``cells`` maps ``(family, value)`` to ``(n, f)``.  Returns
    ``{"gamma": {(family, value): responsibility}, "p": [p0..p5]}``.
    """
    fam_values = []
    for fam_position, family in enumerate(FAMILIES):
        vals = [(value, n, f, (f + _SMOOTH * prior) / (n + _SMOOTH))
                for (fam, value), (n, f) in cells.items() if fam == family]
        fam_values.append(vals)
    centres = []
    for vals in fam_values:
        if vals:
            centres.append(_two_means([rate for _v, _n, _f, rate in vals]))
        else:
            centres.append((0.0, 0.0))
    curve = [prior] * 6
    gamma = {}
    for _round in range(_FIT_ROUNDS):
        gamma = {}
        risky_share = []
        for fam_position, vals in enumerate(fam_values):
            low, high = centres[fam_position]
            separation = high - low
            share = 0.0
            total = 0
            for value, n, _f, rate in vals:
                if separation < _MIN_SEPARATION:
                    responsibility = 0.0
                else:
                    variance = max(_VARIANCE_INFLATION * rate * (1.0 - rate)
                                   / max(n, 1), 1e-5)
                    d_low = (rate - low) ** 2
                    d_high = (rate - high) ** 2
                    z = max(-700.0, min(700.0, (d_high - d_low) / (2.0 * variance)))
                    responsibility = 1.0 / (1.0 + math.exp(z))
                gamma[(FAMILIES[fam_position], value)] = responsibility
                share += responsibility * n
                total += n
            risky_share.append(share / max(1, total))
        # Weighted least squares for the verdict curve p0..p5.
        matrix = [[0.0] * 6 for _ in range(6)]
        vector = [0.0] * 6
        for fam_position, vals in enumerate(fam_values):
            others = [risky_share[j] for j in range(5) if j != fam_position]
            dist = _convolve(others)
            for value, n, _f, rate in vals:
                g = gamma[(FAMILIES[fam_position], value)]
                row = [0.0] * 6
                for k, prob in enumerate(dist):
                    row[k] += (1.0 - g) * prob
                    row[k + 1] += g * prob
                for i in range(6):
                    vector[i] += n * row[i] * rate
                    for j in range(6):
                        matrix[i][j] += n * row[i] * row[j]
        for i in range(6):
            matrix[i][i] += _RIDGE
            vector[i] += _RIDGE * prior
        curve = _isotonic([min(1.0, max(0.0, x)) for x in _solve(matrix, vector)])
        # Model-consistent centres keep the two clusters anchored to the curve.
        updated = []
        for fam_position, vals in enumerate(fam_values):
            others = [risky_share[j] for j in range(5) if j != fam_position]
            dist = _convolve(others)
            high = sum(curve[k + 1] * prob for k, prob in enumerate(dist))
            low = sum(curve[k] * prob for k, prob in enumerate(dist))
            old_low, old_high = centres[fam_position]
            updated.append(((1 - _CENTER_BLEND) * old_low + _CENTER_BLEND * low,
                            (1 - _CENTER_BLEND) * old_high + _CENTER_BLEND * high))
        centres = updated
    return {"gamma": gamma, "p": curve}


def _model_for(index):
    """The fitted model for the index at its current version (memoised)."""
    model = getattr(index, "_eqpipe_model", None)
    if model is not None and model[0] == index.version:
        return model[1]
    cells = {}
    for family, value in index.keys():
        stat = index.examine(family, value)
        cells[(family, value)] = (stat["n"], stat["f"])
    fitted = _fit_model(cells, index.prior())
    index._eqpipe_model = (index.version, fitted)
    return fitted


def score_record(index, cache, record, meter=None, model=None):
    """Score one canonical record against the fitted model."""
    if model is None:
        model = _model_for(index)
    keys = []
    responsibilities = []
    for family in FAMILIES:
        value = key_of(family, record)
        keys.append([family, value])
        stat = cache.lookup(family, value, meter)
        if stat is None:
            bump(meter, "index_probes")
            stat = index.examine(family, value)
            cache.store(family, value, stat)
        responsibilities.append(model["gamma"].get((family, value), 0.0))
    dist = _convolve(responsibilities)
    score = sum(model["p"][s] * prob for s, prob in enumerate(dist))
    return score, keys


def decide(index, cache, records, meter=None):
    """Flag every record whose modelled quarantine probability is high enough."""
    model = _model_for(index)
    hits = []
    for raw in records:
        try:
            record = normalize_record(raw)
        except Rejected:
            bump(meter, "queries_rejected")
            continue
        score, keys = score_record(index, cache, record, meter, model)
        hits.append({"iid": record["eid"], "flag": score >= FLAG_THRESHOLD,
                     "score": score, "keys": keys})
    return hits
