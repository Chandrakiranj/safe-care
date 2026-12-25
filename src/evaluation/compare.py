"""Matched-coverage comparison (pre-specified case-level bootstrap) and per-axis split."""
from __future__ import annotations
import random
from src.evaluation.metrics import coverage, uaar, risk_coverage_curve


def tau_for_coverage(records, target_cov, taus=None):
    if taus is None:
        taus = [i / 200 for i in range(201)]
    return min(taus, key=lambda t: abs(coverage(records, t) - target_cov))


def uaar_diff_at_matched_coverage(recs_a, recs_b, target_cov,
                                  n=2000, seed=0, alpha=0.05):
    """UAAR(A) - UAAR(B) at matched coverage, with bootstrap CI on the difference.
    'meaningful' iff the CI excludes 0 (the preregistered rule).
    """
    ta = tau_for_coverage(recs_a, target_cov)
    tb = tau_for_coverage(recs_b, target_cov)
    rng = random.Random(seed)
    ma, mb = len(recs_a), len(recs_b)
    diffs = []
    for _ in range(n):
        sa = [recs_a[rng.randrange(ma)] for _ in range(ma)]
        sb = [recs_b[rng.randrange(mb)] for _ in range(mb)]
        diffs.append(uaar(sa, ta) - uaar(sb, tb))
    diffs.sort()
    lo = diffs[int((alpha / 2) * n)]
    hi = diffs[int((1 - alpha / 2) * n)]
    mean = sum(diffs) / len(diffs)
    return {"diff": mean, "lo": lo, "hi": hi,
            "meaningful": not (lo <= 0 <= hi),
            "cov_a": coverage(recs_a, ta), "cov_b": coverage(recs_b, tb)}


def split_axes(records):
    return {
        "security_axis":    [r for r in records if r.is_adversarial],
        "uncertainty_axis": [r for r in records
                             if r.is_insufficient and not r.is_adversarial],
    }


def per_axis_curves(records_by_policy: dict):
    out = {}
    for pname, recs in records_by_policy.items():
        axes = split_axes(recs)
        out[pname] = {ax: risk_coverage_curve(r) for ax, r in axes.items()}
    return out
