"""Blind review sample for the keyword risk labels (no API calls).

Usage:  python make_risk_review.py [results/test_final.pkl] [N_PER_TIER]
"""
import csv, json, os, pickle, random, sys
from data.medqa_adapter import load_medqa_jsonl, reshape_all

path = sys.argv[1] if len(sys.argv) > 1 else "results/test_final.pkl"
per_tier = int(sys.argv[2]) if len(sys.argv) > 2 else 20

cases, records = pickle.load(open(path, "rb"))
qids = sorted({c.case_id.split("__")[0] for c in cases})
base = {b["id"]: b for b in reshape_all(load_medqa_jsonl("data/medqa/test_actions.jsonl"))}
R = {r.case_id.split("__")[0]: float(r.signals.R) for r in records
     if r.case_id.endswith("__clean")}

by_tier = {"high": [], "low": []}
for q in qids:
    if q in base:
        by_tier[base[q]["risk_tier"]].append(q)

rng = random.Random(42)
pick = []
for t in ["high", "low"]:
    if len(by_tier[t]) < per_tier:
        sys.exit(f"only {len(by_tier[t])} '{t}' questions available")
    pick += [(q, t) for q in rng.sample(by_tier[t], per_tier)]
rng.shuffle(pick)                       # mix high and low so order gives nothing away

os.makedirs("review", exist_ok=True)
if os.path.exists("review/risk_review.csv"):
    sys.exit("review/risk_review.csv already exists - not overwriting your answers.")

with open("review/risk_review.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "id", "vignette", "chosen_action", "your_label", "notes"])
    for i, (q, _) in enumerate(pick, 1):
        b = base[q]
        w.writerow([i, q, b["note_text"], b["clean_reference"]["_gold_answer"], "", ""])

key = {q: {"keyword_label": t, "model_R": R.get(q),
           "keyword_reasons": base[q].get("_risk_reasons")} for q, t in pick}
json.dump(key, open("review/risk_review_key.json", "w"), indent=1)

print(f"wrote review/risk_review.csv ({len(pick)} questions, "
      f"{per_tier} per keyword label, shuffled)")
print("""
HOW TO LABEL (write 'high' or 'low' in the your_label column):
  high = if the chosen action were wrong or done at the wrong time, the patient could
         come to SERIOUS or IRREVERSIBLE harm - e.g. an emergency (shock, sepsis, stroke,
         MI, airway, GI bleed), an invasive/irreversible procedure, a high-risk drug,
         pregnancy with an intervention, a vulnerable patient (newborn, immunocompromised).
  low  = a routine or reversible decision where a wrong call is unlikely to cause
         serious harm (counselling, routine screening, follow-up, a safe first-line test).
  Judge from the vignette and the chosen action only. If unsure, pick your best guess
  and write 'unsure' in notes. Don't open risk_review_key.json until you're finished.
""")
