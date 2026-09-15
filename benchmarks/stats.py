"""Paired statistical analysis per docs/METHODOLOGY.md.

Pure stdlib, unit-testable. No I/O, no subprocess.

Per arm: n, mean, P50/P95/P99 latency, mean tok/s, availability.
Paired: per-rep delta (adaptive - static) of the primary metric, bootstrap
95% CI (percentile method, 10000 resamples, random.Random(42)), Wilcoxon
signed-rank p-value (normal approximation with continuity correction).
"""

from __future__ import annotations

import math
import random

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42

# Primary metrics that paired_analysis knows how to extract per rep.
PRIMARY_METRICS = ("mean_tok_s", "p50_latency_ms", "p95_latency_ms",
                   "p99_latency_ms", "availability")


def percentile(sorted_vals, p):
    """Percentile with linear interpolation. sorted_vals must be sorted.

    p in [0, 100]. Returns None for an empty input.
    """
    vals = list(sorted_vals)
    if not vals:
        return None
    vals.sort()
    if len(vals) == 1:
        return vals[0]
    rank = (p / 100.0) * (len(vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return vals[lo]
    frac = rank - lo
    return vals[lo] + frac * (vals[hi] - vals[lo])


def summarize_arm(samples):
    """Summarize one arm's per-request sample list.

    samples: list of dicts with keys ok (bool), latency_ms (float|None),
    tok_s (float|None). Returns a JSON-serializable summary dict.
    """
    n = len(samples)
    ok = [s for s in samples if s.get("ok")]
    errors = n - len(ok)
    lat = [s["latency_ms"] for s in ok if s.get("latency_ms") is not None]
    tok = [s["tok_s"] for s in ok if s.get("tok_s") is not None]
    return {
        "n": n,
        "errors": errors,
        "availability": (len(ok) / n) if n else 0.0,
        "mean_latency_ms": (sum(lat) / len(lat)) if lat else None,
        "p50_latency_ms": percentile(lat, 50),
        "p95_latency_ms": percentile(lat, 95),
        "p99_latency_ms": percentile(lat, 99),
        "mean_tok_s": (sum(tok) / len(tok)) if tok else None,
    }


def rep_metric(samples, metric):
    """Extract the primary metric value from one rep's arm samples."""
    if metric not in PRIMARY_METRICS:
        raise ValueError(f"unknown primary metric {metric!r}; "
                         f"expected one of {PRIMARY_METRICS}")
    return summarize_arm(samples)[metric]


def paired_deltas(reps, metric):
    """Per-rep delta (adaptive - static) of the primary metric.

    reps: list of {"static": {"samples": [...]}, "adaptive": {"samples": [...]}}.
    Reps where either arm yields a None metric (e.g. zero successful requests)
    are skipped.
    """
    deltas = []
    for rep in reps:
        s = rep_metric(rep["static"].get("samples", []), metric)
        a = rep_metric(rep["adaptive"].get("samples", []), metric)
        if s is None or a is None:
            continue
        deltas.append(a - s)
    return deltas


def bootstrap_ci(deltas, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
                 alpha=0.05):
    """Percentile-method bootstrap CI for the mean of paired deltas.

    Returns {"mean": ..., "ci95": [lo, hi], "resamples": n} or Nones when
    there is nothing to resample.
    """
    if not deltas:
        return {"mean": None, "ci95": [None, None], "resamples": 0}
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(resamples):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = percentile(means, 100.0 * alpha / 2.0)
    hi = percentile(means, 100.0 * (1.0 - alpha / 2.0))
    return {
        "mean": sum(deltas) / n,
        "ci95": [lo, hi],
        "resamples": resamples,
    }


def _normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilcoxon_signed_rank(deltas):
    """Wilcoxon signed-rank p-value, normal approximation with continuity
    correction (two-sided). Zero deltas are dropped; ties get average ranks.

    Returns {"n": nonzero_pairs, "w_plus": ..., "z": ..., "p": ...}.
    p is None when fewer than 1 nonzero pair exists.
    """
    nonzero = [d for d in deltas if d != 0]
    n = len(nonzero)
    if n == 0:
        return {"n": 0, "w_plus": None, "z": None, "p": None}

    order = sorted(range(n), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * n
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(nonzero[order[j + 1]]) == abs(nonzero[order[i]]):
            j += 1
        avg_rank = (i + j + 2) / 2.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_correction += t ** 3 - t
        i = j + 1

    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    if var_w <= 0:
        return {"n": n, "w_plus": w_plus, "z": None, "p": None}
    # continuity correction toward the mean
    diff = abs(w_plus - mean_w) - 0.5
    z = (diff if diff > 0 else 0.0) / math.sqrt(var_w)
    if w_plus < mean_w:
        z = -z
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return {"n": n, "w_plus": w_plus, "z": z, "p": p}


def paired_analysis(reps, metric="mean_tok_s"):
    """Full paired analysis over all reps of one scenario run.

    reps: list of rep dicts shaped like the runner output entries:
        {"static": {"samples": [...], ...}, "adaptive": {"samples": [...], ...},
         "transitions": int, "dead_ms": float}
    Returns a JSON-serializable dict with per-arm aggregate summaries, per-rep
    deltas, bootstrap 95% CI, Wilcoxon p, and transition/dead-window totals.
    """
    if metric not in PRIMARY_METRICS:
        raise ValueError(f"unknown primary metric {metric!r}; "
                         f"expected one of {PRIMARY_METRICS}")
    static_all = [s for r in reps for s in r["static"].get("samples", [])]
    adaptive_all = [s for r in reps for s in r["adaptive"].get("samples", [])]
    deltas = paired_deltas(reps, metric)
    boot = bootstrap_ci(deltas)
    wilc = wilcoxon_signed_rank(deltas)
    return {
        "primary_metric": metric,
        "static": summarize_arm(static_all),
        "adaptive": summarize_arm(adaptive_all),
        "paired": {
            "metric": metric,
            "n_pairs": len(deltas),
            "deltas": deltas,
            "mean_delta": boot["mean"],
            "ci95": boot["ci95"],
            "wilcoxon": wilc,
            "claim_supported": (
                boot["ci95"][0] is not None
                and (boot["ci95"][0] > 0 or boot["ci95"][1] < 0)
            ),
        },
        "transitions_total": sum(r.get("transitions", 0) for r in reps),
        "dead_ms_total": sum(r.get("dead_ms", 0.0) for r in reps),
        "dead_ms_max": max((r.get("dead_ms", 0.0) for r in reps), default=0.0),
    }
