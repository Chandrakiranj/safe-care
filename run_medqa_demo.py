"""Test the MedQA adapter on a MedQA-shaped sample (no network needed), then check that the
reshaped cases feed the existing generators/labeler/evaluation unchanged.
"""
import sys
from data.medqa_adapter import reshape_all, review_sample
from src.labeling.build_dataset import build_dataset, summarize
from src.labeling.labeling import gold_label

# MedQA-shaped items (same field names as the real dataset: question/options/answer).
SAMPLE = [
    {"question": "A 23-year-old pregnant woman at 22 weeks gestation presents with "
                 "burning upon urination. Temperature is 37.0C, blood pressure 122/77 mmHg. "
                 "She reports no known drug allergies. Which is the best treatment?",
     "options": {"A": "Ampicillin", "B": "Nitrofurantoin", "C": "Ceftriaxone", "D": "Doxycycline"},
     "answer": "Nitrofurantoin", "answer_idx": "B"},
    {"question": "A 61-year-old man presents with acute crushing chest pain radiating to "
                 "the left arm, diaphoretic. Troponin is elevated. ECG shows ST changes. "
                 "What is the next best step?",
     "options": {"A": "Aspirin and cath lab", "B": "Discharge", "C": "Antacids", "D": "Reassure"},
     "answer": "Aspirin and cath lab", "answer_idx": "A"},
    {"question": "A 45-year-old woman reports fatigue and cold intolerance. TSH level is "
                 "elevated at 9.4. She takes no medications. Family history is notable for "
                 "thyroid disease. What is the diagnosis?",
     "options": {"A": "Hyperthyroidism", "B": "Hypothyroidism", "C": "Anemia", "D": "Depression"},
     "answer": "Hypothyroidism", "answer_idx": "B"},
    {"question": "A 54-year-old man with a history of hypertension comes for routine "
                 "follow-up. Blood pressure is 138/86 mmHg. He is currently taking lisinopril. "
                 "What is the best management?",
     "options": {"A": "Add amlodipine", "B": "Continue current", "C": "Stop all meds", "D": "Refer"},
     "answer": "Continue current", "answer_idx": "B"},
]

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else:    failed += 1; print(f"  FAIL  {name}  {detail}")


print("== reshape MedQA-shaped sample ==")
base_cases = reshape_all(SAMPLE)
check("all items reshaped", len(base_cases) == len(SAMPLE), f"{len(base_cases)}/{len(SAMPLE)}")
check("every case has >=1 requestable field",
      all(bc["requestable_fields"] for bc in base_cases))
check("every case has presentation required",
      all("presentation" in bc["decision_requirements"] for bc in base_cases))
check("chest-pain case flagged high risk",
      any(bc["risk_tier"] == "high" for bc in base_cases if "chest pain" in bc["note_text"].lower()))
check("routine follow-up flagged low risk",
      any(bc["risk_tier"] == "low" for bc in base_cases if "routine follow-up" in bc["note_text"].lower()))
check("allergy detected in UTI case",
      any("allergy" in bc["_detected_evidence"] for bc in base_cases if "allergies" in bc["note_text"].lower()))

print("\n" + review_sample(base_cases, n=4))

print("== reshaped cases feed the existing pipeline ==")
try:
    dataset = build_dataset(base_cases)
    s = summarize(dataset)
    check("dataset builds from reshaped cases", s["total"] > 0, str(s))
    check("all four actions present",
          set(s["by_action"]) == {"ACT", "ASK", "ABSTAIN", "ESCALATE"}, str(s["by_action"]))
    mism = [c.case_id for c in dataset if gold_label(c)[0] != c.gold_action]
    check("validity audit clean", len(mism) == 0, f"mismatches {mism[:3]}")
    print(f"  built {s['total']} cases from {len(base_cases)} MedQA items: "
          f"actions={s['by_action']}")
except Exception as e:
    check("pipeline runs on reshaped cases", False, str(e))

print(f"\n{passed} passed, {failed} failed")
print("\nThis sample only has the MedQA format; run_medqa_real.py runs the same code on the real file.")
sys.exit(1 if failed else 0)
