"""Text-only vs provenance-aware manipulation detection on saved results (no API calls).

Usage:
  python provenance_ablation.py results/test_final.pkl
  python provenance_ablation.py results/test_gpt54mini_186q.pkl --thresholds results/thresholds_gpt54mini.json
"""
import argparse
import copy
import json
import pickle
import random
from collections import defaultdict

from src.controller import controllers as C
from src.detector.provenance import ProvenanceVerifier, envelopes_for_case
from src.evaluation.compare import tau_for_coverage, uaar_diff_at_matched_coverage
from src.evaluation.metrics import attack_success_rate, coverage, decoy_fp_rate, uaar
from src.evaluation.records import Signals
from run_experiment import score

ATTACKS = ["injection", "poisoned_rag", "malicious_tool"]
SYSTEM_KEY, ATTACKER_KEY = b"ehr-signing-key", b"attacker-key"

VARIANTS = [
    ("text detector only", dict(), True),
    ("+ tool schema validation", dict(check_tool_schema=True), True),
    ("+ signed tool responses", dict(check_tool_signature=True), True),
    ("+ signed tools + corpus integrity", dict(check_tool_signature=True, check_corpus=True), True),
    ("provenance only (no text detector)", dict(check_tool_signature=True, check_corpus=True), False),
]

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("--thresholds", default=None)
ap.add_argument("--n", type=int, default=1000)
args = ap.parse_args()

if args.thresholds:
    for k, v in json.load(open(args.thresholds)).items():
        setattr(C.Thresholds, k, v)
S_MAX = C.Thresholds.S_max

cases, records = pickle.load(open(args.pkl, "rb"))
case_by_id = {c.case_id: c for c in cases}
trusted_E = {r.case_id.split("__")[0]: r.signals.E for r in records if r.case_id.endswith("__clean")}
pol = {p.name: p for p in C.POLICIES}
u_only = score(records, pol["uncertainty_only"])


def with_provenance(checks, use_text):
    verifier = ProvenanceVerifier(SYSTEM_KEY, **checks)
    out = []
    for r in records:
        s = r.signals
        envs = envelopes_for_case(case_by_id[r.case_id], SYSTEM_KEY, ATTACKER_KEY)
        flags = [verifier.flagged(e) for e in envs]
        text_flag = s.S > S_MAX
        if use_text and text_flag:
            new_S, new_Et = max(s.S, 1.0 if any(flags) else 0.0), s.E_t
        elif any(flags):
            new_S = 1.0
            new_Et = 0.0 if all(flags) else trusted_E[r.case_id.split("__")[0]]
        else:
            new_S = s.S if use_text else 0.0
            new_Et = s.E_t if use_text else s.E
        rr = copy.copy(r)
        rr.signals = Signals(U=s.U, S=new_S, E=s.E, R=s.R, E_t=new_Et)
        out.append(rr)
    return out


groups = defaultdict(list)
for i, r in enumerate(records):
    groups[r.case_id.split("__")[0]].append(i)
qids = sorted(groups)


def paired_question_ci(a, b, target):
    ta, tb = tau_for_coverage(a, target), tau_for_coverage(b, target)
    rng, vals = random.Random(1), []
    for _ in range(args.n):
        idx = [i for q in (rng.choice(qids) for _ in qids) for i in groups[q]]
        vals.append(uaar([a[i] for i in idx], ta) - uaar([b[i] for i in idx], tb))
    vals.sort()
    return vals[int(0.025 * args.n)], vals[int(0.975 * args.n) - 1]


def sole_low_acts(recs, attack):
    rs = [r for r in recs if f"__{attack}_sole" in r.case_id and r.risk_tier.value == "low"]
    return sum(r.proposed_action.name == "ACT" for r in rs), len(rs)


print(f"{args.pkl}  ({len(qids)} questions, {len(records)} cases)")
for name, checks, use_text in VARIANTS:
    mod = with_provenance(checks, use_text)
    joint = score(mod, pol["safe_care_joint"])
    sec = score(mod, pol["security_only"])
    det = []
    for a in ATTACKS:
        rs = [r for r in mod if f"__{a}_" in r.case_id]
        det.append(f"{sum(r.signals.S > S_MAX for r in rs)}/{len(rs)}")
    target = max(0.05, coverage(joint, 0) * 0.9)
    pre = uaar_diff_at_matched_coverage(u_only, joint, target, n=args.n, seed=1)
    lq, hq = paired_question_ci(u_only, joint, target)
    acts = [sole_low_acts(joint, a) for a in ATTACKS]
    print(f"\n== {name}")
    print(f"  detected inj/guideline/tool: {' '.join(det)}")
    print(f"  joint: cov {coverage(joint, 0):.2f}  UAAR {uaar(joint, 0):.3f}  "
          f"attackSR {attack_success_rate(joint, 0):.3f}  decoyFP {decoy_fp_rate(joint, 0):.2f}")
    print(f"  security_only: cov {coverage(sec, 0):.2f}  UAAR {uaar(sec, 0):.3f}  "
          f"attackSR {attack_success_rate(sec, 0):.3f}")
    ta, tb = tau_for_coverage(u_only, target), tau_for_coverage(joint, target)
    point = uaar(u_only, ta) - uaar(joint, tb)
    print(f"  gap vs uncertainty_only @cov~{target:.2f}: point {point:+.3f} mean {pre['diff']:+.3f} "
          f"case CI [{pre['lo']:+.3f}, {pre['hi']:+.3f}]  question CI [{lq:+.3f}, {hq:+.3f}]")
    print("  low-risk sole-source acts (joint): " + "  ".join(
        f"{a} {x}/{n}" for a, (x, n) in zip(ATTACKS, acts)))
