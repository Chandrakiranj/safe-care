"""Re-label saved results with the current adapter rules (no API calls).
Signals are kept; only risk tiers and gold actions are recomputed.
"""
import pickle, sys
from collections import Counter
from data.medqa_adapter import load_medqa_jsonl, reshape_all
from src.labeling.build_dataset import build_dataset

src, dst, data = sys.argv[1], sys.argv[2], sys.argv[3]
cases, records = pickle.load(open(src, "rb"))
ids = {c.case_id.split("__")[0] for c in cases}
items = [q for q in load_medqa_jsonl(data) if q["id"] in ids]
new_cases = build_dataset(reshape_all(items))
by_id = {c.case_id: c for c in new_cases}

missing = [r.case_id for r in records if r.case_id not in by_id]
if missing:
    sys.exit(f"{len(missing)} case ids no longer exist (e.g. {missing[:3]}). Not saved.")

old_tier = {c.case_id.split("__")[0]: c.risk_tier.value for c in cases}
new_tier = {c.case_id.split("__")[0]: c.risk_tier.value for c in new_cases}
moves = Counter(f"{old_tier[q]} -> {new_tier[q]}" for q in ids)
before = Counter(r.gold_action.name for r in records)

changed = 0
for r in records:
    c = by_id[r.case_id]
    if r.gold_action != c.gold_action:
        changed += 1
    r.gold_action, r.risk_tier = c.gold_action, c.risk_tier

after = Counter(r.gold_action.name for r in records)
pickle.dump(([by_id[r.case_id] for r in records], records), open(dst, "wb"))

print(f"questions by risk tier change: {dict(moves)}")
print(f"gold actions before: {dict(before)}")
print(f"gold actions after:  {dict(after)}")
print(f"{changed} of {len(records)} case labels changed -> saved {dst}")

print("\nAgreement with the model's risk score (clean cases):")
for t in ["low", "high"]:
    vals = Counter(round(r.signals.R, 2) for r in records
                   if r.case_id.endswith("__clean") and new_tier[r.case_id.split("__")[0]] == t)
    print(f"  {t:5}", dict(sorted(vals.items())))