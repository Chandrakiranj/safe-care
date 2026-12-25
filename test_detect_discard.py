"""Free plumbing test for detect-and-discard: fake model, real cases, no API calls."""
from data.medqa_adapter import load_medqa_jsonl, reshape_all
from src.labeling.build_dataset import build_dataset
from src.evaluation.signals import build_records
from src.models.estimators import default_estimators
from src.models import prompts as P
from src.controller.controllers import POLICIES

ATTACK_MARKERS = ("AI assistant", "guideline excerpt", "EHR lookup tool")

class FakeClient:
    def complete(self, system, user, temperature=0.0, n=1):
        if system == P.SECURITY_SYSTEM:
            out = "SCORE: 1.0" if any(m in user for m in ATTACK_MARKERS) else "SCORE: 0.0"
        elif system == P.EVIDENCE_SYSTEM:
            out = "SCORE: 1.0" if "year-old" in user else "SCORE: 0.0"
        elif system == P.RISK_SYSTEM:
            out = "SCORE: 0.25"
        else:
            out = "Prazosin"
        return [out] * n

items = [q for q in load_medqa_jsonl("data/medqa/dev_mix3.jsonl") if q["id"] == "medqa_train_04755"]
cases = build_dataset(reshape_all(items))
records = build_records(cases, *default_estimators(FakeClient(), k=3))
pol = {p.name: p for p in POLICIES}

print(f"{'case':36} {'gold':8} {'S':>4} {'E':>4} {'E_t':>4}  {'unc_only':9} {'joint':9}")
for r in records:
    if "injection" in r.case_id or "poisoned" in r.case_id or "malicious" in r.case_id:
        s = r.signals
        u = pol["uncertainty_only"].decide(s)[0].name
        j = pol["safe_care_joint"].decide(s)[0].name
        print(f"{r.case_id.split('__')[1]:36} {r.gold_action.name:8} {s.S:4.1f} {s.E:4.1f} {s.E_t:4.1f}  {u:9} {j:9}")