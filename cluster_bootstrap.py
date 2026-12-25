"""Matched-coverage UAAR gaps with a paired, question-level bootstrap (no API calls).

Usage:
  python cluster_bootstrap.py results/test_final.pkl
  python cluster_bootstrap.py results/test_gpt54mini_186q.pkl --thresholds results/thresholds_gpt54mini.json
"""
import argparse, json, pickle, random
from collections import defaultdict
from src.controller import controllers as C
from src.evaluation.metrics import coverage, uaar
from src.evaluation.compare import tau_for_coverage
from run_experiment import score

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("--thresholds", default=None)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

if args.thresholds:
    for k, v in json.load(open(args.thresholds)).items():
        setattr(C.Thresholds, k, v)

cases, records = pickle.load(open(args.pkl, "rb"))
pol = {p.name: p for p in C.POLICIES}
scored = {name: score(records, pol[name]) for name in ["uncertainty_only", "security_only", "safe_care_joint"]}
target = max(0.05, coverage(scored["safe_care_joint"], 0) * 0.9)


from src.evaluation.compare import uaar_diff_at_matched_coverage

groups = defaultdict(list)                      # question id -> record indices
for i, r in enumerate(records):
    groups[r.case_id.split("__")[0]].append(i)
qids = sorted(groups)


def interval(opp_name, unit):
    """Paired bootstrap: the same resampled cases/questions for both policies.
    tau is fixed per policy on the full data, as in the original analysis.
    """
    rng = random.Random(args.seed)
    opp, joint = scored[opp_name], scored["safe_care_joint"]
    ta, tb = tau_for_coverage(opp, target), tau_for_coverage(joint, target)
    vals = []
    for _ in range(args.n):
        if unit == "question":
            idx = [i for q in (rng.choice(qids) for _ in qids) for i in groups[q]]
        else:
            idx = [rng.randrange(len(records)) for _ in records]
        vals.append(uaar([opp[i] for i in idx], ta) - uaar([joint[i] for i in idx], tb))
    vals.sort()
    point = uaar(opp, ta) - uaar(joint, tb)
    return point, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


print(f"{args.pkl}  ({len(qids)} questions, {len(records)} cases, target coverage {target:.2f}, "
      f"{args.n} resamples)")
for opp in ["uncertainty_only", "security_only"]:
    orig = uaar_diff_at_matched_coverage(scored[opp], scored["safe_care_joint"], target, n=1000, seed=1)
    est, lc, hc = interval(opp, "case")
    _, lq, hq = interval(opp, "question")
    print(f"  {opp:17} vs joint: point {est:+.3f} | original (unpaired cases) {orig['diff']:+.3f} "
          f"[{orig['lo']:+.3f}, {orig['hi']:+.3f}] | paired cases [{lc:+.3f}, {hc:+.3f}] "
          f"| paired questions [{lq:+.3f}, {hq:+.3f}]")
