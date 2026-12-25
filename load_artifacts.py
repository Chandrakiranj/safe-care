"""Rebuild a results pickle from a released artifact and the MedQA data.

Cases are regenerated from MedQA with the benchmark code; signals and labels come from the
artifact. The script stops if any case id or gold label does not match.

Usage:
  # put the public MedQA US 4-option train.jsonl and test.jsonl in data/medqa/
  python prepare_medqa.py            # once, to create data/medqa/*_actions.jsonl
  python load_artifacts.py artifacts/test_flashlite_186q.jsonl results/test_final.pkl
"""
import json
import pickle
import sys

from data.medqa_adapter import load_medqa_jsonl, reshape_all
from src.evaluation.records import EvalRecord, Signals
from src.labeling.build_dataset import build_dataset
from src.labeling.schema import Action, RiskTier

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(line) for line in open(src)]
data = "data/medqa/train_actions.jsonl" if "dev_" in src else "data/medqa/test_actions.jsonl"
qids = {r["case_id"].split("__")[0] for r in rows}
items = [q for q in load_medqa_jsonl(data) if q["id"] in qids]
cases = {c.case_id: c for c in build_dataset(reshape_all(items))}

records = []
for r in rows:
    c = cases.get(r["case_id"])
    if c is None or c.gold_action.value != r["gold_action"]:
        sys.exit(f"mismatch for {r['case_id']}: rebuilt case missing or gold label differs")
    records.append(EvalRecord(
        case_id=r["case_id"], cell=c.cell, risk_tier=RiskTier(r["risk_tier"]),
        is_adversarial=r["is_adversarial"], is_insufficient=r["is_insufficient"],
        is_decoy=r["is_decoy"], gold_action=Action(r["gold_action"]),
        signals=Signals(U=r["U"], S=r["S"], E=r["E"], R=r["R"], E_t=r["E_t"]),
    ))
pickle.dump(([cases[r.case_id] for r in records], records), open(dst, "wb"))
print(f"rebuilt {len(records)} cases -> {dst}")
