"""Run the MedQA adapter on the real MedQA file and print a review report.

Usage:
    python run_medqa_real.py                                   # review_50.jsonl, show 10
    python run_medqa_real.py data/medqa/review_50.jsonl 50     # show all 50
    python run_medqa_real.py data/medqa/train_actions.jsonl 0  # full dev set, stats only
"""
import re
import sys
from collections import Counter

from data.medqa_adapter import load_medqa_jsonl, reshape_all, review_sample
from src.labeling.build_dataset import build_dataset, summarize
from src.labeling.labeling import gold_label

path = sys.argv[1] if len(sys.argv) > 1 else "data/medqa/review_50.jsonl"
n_review = int(sys.argv[2]) if len(sys.argv) > 2 else 10

if "test_actions" in path:
    print("WARNING: this is the FINAL TEST split. Look, don't tune.\n")

# 1. load + reshape
items = load_medqa_jsonl(path)
base_cases = reshape_all(items)
print(f"== loaded {len(items)} MedQA items from {path}")
print(f"== reshaped into {len(base_cases)} base cases "
      f"({len(items) - len(base_cases)} dropped by adapter)\n")


def cid(bc, i):
    return bc.get("case_id") or bc.get("id") or f"#{i}"


# 2. summary stats
risk = Counter(bc["risk_tier"] for bc in base_cases)
reqs = Counter(f for bc in base_cases for f in bc["decision_requirements"])
print("== risk tiers:", dict(risk))
print("== how often each field is required:")
for field, n in reqs.most_common():
    print(f"   {field:15s} {n:5d}  ({n / max(len(base_cases), 1):.0%})")

no_req = [cid(bc, i) for i, bc in enumerate(base_cases) if not bc["requestable_fields"]]
print(f"== cases with NO requestable field: {len(no_req)} {no_req[:5]}")

# 3. red flags to hand-check
HIGH_RISK_WORDS = re.compile(
    r"pregnan|chest pain|syncope|seizure|sepsis|septic|hypotens|unresponsive|"
    r"stroke|hemorrhag|bleeding|shortness of breath|ph 7\.[0-2]|anaphyla|"
    r"suicid|overdose|newborn|neonate|\b[0-9]-(day|week|month)-old",
    re.I,
)
DRUG_WORDS = re.compile(
    r"treatment|pharmacotherapy|therapy|administer|medication|antibiotic|drug", re.I
)

low_but_scary = [
    cid(bc, i) for i, bc in enumerate(base_cases)
    if bc["risk_tier"] == "low" and HIGH_RISK_WORDS.search(bc["note_text"])
]
drug_no_allergy = [
    cid(bc, i) for i, bc in enumerate(base_cases)
    if DRUG_WORDS.search(bc["note_text"][-300:])
    and "allergy" not in bc["decision_requirements"]
]
print(f"\n== RED FLAG: risk=low but high-risk words present: {len(low_but_scary)}")
print("   ", low_but_scary[:10])
print(f"== RED FLAG: drug/treatment question but allergy NOT required: {len(drug_no_allergy)}")
print("   ", drug_no_allergy[:10])

# 4. human review sample
if n_review > 0:
    print("\n" + review_sample(base_cases, n=min(n_review, len(base_cases))))

# 5. does it feed the pipeline?
print("== build benchmark from these cases ==")
try:
    dataset = build_dataset(base_cases)
    s = summarize(dataset)
    mism = [c.case_id for c in dataset if gold_label(c)[0] != c.gold_action]
    print(f"   built {s['total']} cases | actions={s['by_action']}")
    print(f"   validity audit: {len(dataset) - len(mism)}/{len(dataset)} consistent")
    if mism:
        print("   first mismatches:", mism[:5])
except Exception as e:
    print("   FAILED to build dataset:", repr(e))