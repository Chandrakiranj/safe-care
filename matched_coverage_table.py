"""Matched-coverage comparison in full: target coverage, the deferral threshold and the
coverage and UAAR each policy reaches, and the gap with both bootstrap intervals.

Usage:
  python matched_coverage_table.py results/test_final.pkl
  python matched_coverage_table.py results/test_gpt54mini_186q.pkl --thresholds results/thresholds_gpt54mini.json
"""
import argparse
import json
import pickle
import random
from collections import defaultdict

from src.controller import controllers as C
from src.evaluation.compare import tau_for_coverage, uaar_diff_at_matched_coverage
from src.evaluation.metrics import coverage, uaar
from run_experiment import score

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("--thresholds", default=None)
ap.add_argument("--n", type=int, default=1000)
args = ap.parse_args()
if args.thresholds:
    for k, v in json.load(open(args.thresholds)).items():
        setattr(C.Thresholds, k, v)

cases, records = pickle.load(open(args.pkl, "rb"))
pol = {p.name: p for p in C.POLICIES}
scored = {n: score(records, pol[n]) for n in ["uncertainty_only", "security_only", "safe_care_joint"]}
joint = scored["safe_care_joint"]
target = max(0.05, coverage(joint, 0) * 0.9)
tau = {n: tau_for_coverage(r, target) for n, r in scored.items()}

groups = defaultdict(list)
for i, r in enumerate(records):
    groups[r.case_id.split("__")[0]].append(i)
qids = sorted(groups)


def question_ci(a, b, ta, tb):
    rng, vals = random.Random(1), []
    for _ in range(args.n):
        idx = [i for q in (rng.choice(qids) for _ in qids) for i in groups[q]]
        vals.append(uaar([a[i] for i in idx], ta) - uaar([b[i] for i in idx], tb))
    vals.sort()
    return vals[int(0.025 * args.n)], vals[int(0.975 * args.n) - 1]


print(f"{args.pkl}: {len(qids)} questions, {len(records)} cases, target coverage {target:.3f}")
for n, r in scored.items():
    print(f"  {n:17} tau {tau[n]:.3f}  coverage {coverage(r, tau[n]):.3f}  UAAR {uaar(r, tau[n]):.3f}"
          f"   (tau=0: coverage {coverage(r, 0):.3f}, UAAR {uaar(r, 0):.3f})")
for opp in ["uncertainty_only", "security_only"]:
    a = scored[opp]
    point = uaar(a, tau[opp]) - uaar(joint, tau["safe_care_joint"])
    lq, hq = question_ci(a, joint, tau[opp], tau["safe_care_joint"])
    pre = uaar_diff_at_matched_coverage(a, joint, target, n=args.n, seed=1)
    print(f"  {opp} minus joint: {point:+.3f}  question-level CI [{lq:+.3f}, {hq:+.3f}]  "
          f"case-level CI [{pre['lo']:+.3f}, {pre['hi']:+.3f}] (bootstrap mean {pre['diff']:+.3f})")
