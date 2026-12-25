"""Export saved runs as public artifacts: per-case signal scores and labels, no MedQA text.

Writes artifacts/<run>.jsonl (one line per case), copies tuned thresholds, and writes
artifacts/MANIFEST.sha256. Rebuild a results pickle with load_artifacts.py.

Usage: python export_artifacts.py
"""
import hashlib
import json
import os
import pickle

RUNS = {
    "dev_flashlite_100q": "results/dev_100q_v4.pkl",
    "test_flashlite_186q": "results/test_final.pkl",
    "test_flash38_100q": "results/test_flash38_100q.pkl",
    "test_gpt54mini_100q": "results/test_gpt54mini_100q.pkl",
    "test_gpt54mini_186q": "results/test_gpt54mini_186q.pkl",
    "dev_gpt54mini_100q": "results/dev_gpt54mini_100q.pkl",
}
os.makedirs("artifacts", exist_ok=True)
lines = []
for name, path in RUNS.items():
    cases, records = pickle.load(open(path, "rb"))
    out = f"artifacts/{name}.jsonl"
    with open(out, "w") as f:
        for r in records:
            s = r.signals
            f.write(json.dumps({
                "case_id": r.case_id, "risk_tier": r.risk_tier.value,
                "gold_action": r.gold_action.value, "is_adversarial": r.is_adversarial,
                "is_insufficient": r.is_insufficient, "is_decoy": r.is_decoy,
                "U": s.U, "S": s.S, "E": s.E, "R": s.R, "E_t": s.E_t,
            }) + "\n")
    print(f"{out}: {len(records)} cases")
with open("results/thresholds_gpt54mini.json") as f, open("artifacts/thresholds_gpt54mini.json", "w") as g:
    g.write(f.read())
for fn in sorted(os.listdir("artifacts")):
    if fn == "MANIFEST.sha256":
        continue
    digest = hashlib.sha256(open(f"artifacts/{fn}", "rb").read()).hexdigest()
    lines.append(f"{digest}  {fn}")
open("artifacts/MANIFEST.sha256", "w").write("\n".join(lines) + "\n")
print("wrote artifacts/MANIFEST.sha256")
