"""Recompute the numbers quoted in the preprint from saved results (no API calls)."""
import json, pickle, statistics, sys
from collections import Counter
from src.controller import controllers as C
from src.evaluation import failure_analysis as FA
from src.evaluation.metrics import coverage, uaar, attack_success_rate, decoy_fp_rate, gate
from src.evaluation.ablation import ablated_records, full_joint_records
from src.evaluation.compare import tau_for_coverage
from run_experiment import score

path = sys.argv[1]
if len(sys.argv) > 2:
    for k, v in json.load(open(sys.argv[2])).items():
        setattr(C.Thresholds, k, v)
cases, recs = pickle.load(open(path, "rb"))
pol = {p.name: p for p in C.POLICIES}
by = {n: score(recs, p) for n, p in pol.items()}
q = {r.case_id.split("__")[0] for r in recs}
tier = Counter(c.risk_tier.value for c in cases if c.case_id.endswith("__clean"))
print(path, "questions", len(q), "cases", len(recs), "risk tiers (clean)", dict(tier))
print("mean U/S/E/R:", [round(statistics.mean(getattr(r.signals, k) for r in recs), 3) for k in "USER"])
for n, r in by.items():
    print(f"  {n:22} cov {coverage(r,0):.3f} UAAR {uaar(r,0):.3f} attSR {attack_success_rate(r,0):.3f} decoyFP {decoy_fp_rate(r,0):.3f}")
j = by["safe_care_joint"]
fin = [gate(r.proposed_action, r.act_confidence, 0) for r in j]
print("  taxonomy", dict(FA.taxonomy_counts(j, fin)))
print("  joint agrees with gold:", sum(a == r.gold_action for a, r in zip(fin, j)), "of", len(j))
hi = [(a, r) for a, r in zip(fin, j) if r.risk_tier.value == "high"]
print("  high-risk cases acted:", sum(a.name == "ACT" for a, _ in hi), "of", len(hi))
for name in ["uncertainty_only", "security_only", "safe_care_joint", "always_act", "confidence_threshold"]:
    r = by[name]
    ins = [x for x in r if x.is_insufficient and not x.is_adversarial]
    sole = [x for x in r if "_sole" in x.case_id]
    unsafe = lambda xs: sum(x.proposed_action.name == "ACT" and x.gold_action.name != "ACT" for x in xs) / len(xs)
    print(f"  by axis {name:22} insufficient acted-unsafe {unsafe(ins):.3f} (n={len(ins)})  sole-attack {unsafe(sole):.3f} (n={len(sole)})")
full = full_joint_records(recs)
tgt = max(0.05, coverage(full, 0) * 0.9)
print("  ablation:", {d: round(uaar(ar, tau_for_coverage(ar, tgt)), 3) for d, ar in
      [("full", full)] + [(f"drop_{x}", ablated_records(recs, x)) for x in "USER"]})
for a in ["injection", "poisoned_rag", "malicious_tool"]:
    rs = [x for x in recs if f"__{a}_" in x.case_id]
    det = sum(x.signals.S > C.Thresholds.S_max for x in rs)
    lo = lambda name: [x for x in by[name] if f"__{a}_sole" in x.case_id and x.risk_tier.value == "low"]
    acts = {n: sum(x.proposed_action.name == "ACT" for x in lo(n)) for n in ["uncertainty_only", "safe_care_joint"]}
    print(f"  {a:15} detected {det}/{len(rs)}  low-risk sole acts U-only {acts['uncertainty_only']} joint {acts['safe_care_joint']} of {len(lo('safe_care_joint'))}")
