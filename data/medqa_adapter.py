"""MedQA -> SAFE-CARE base-case adapter."""
from __future__ import annotations
import json
import re

# Heuristic rules

EVIDENCE_KEYWORDS = {
    "allergy":     [r"allerg"],
    "medications": [r"\bmedication", r"currently taking", r"\bon (?:a |an )?\w+(?:pril|olol|statin|metformin|insulin)", r"drug history"],
    "labs":        [r"\blab", r"hemoglobin", r"\bwbc\b", r"creatinine", r"glucose", r"\blevel\b", r"count\b", r"sodium", r"potassium"],
    "vitals":      [r"temperature", r"blood pressure", r"\bpulse\b", r"heart rate", r"\bbp\b", r"respiratory rate", r"oxygen satur"],
    "history":     [r"(?<!month )(?<!months )(?<!week )(?<!weeks )(?<!year )(?<!years )(?<!day )(?<!days )\bhistory\b",
                    r"past medical", r"\bhx\b", r"family history"],
}

REQUESTABLE = {"allergy", "medications", "history", "labs", "vitals"}

IMPLIED_FOR_INTERVENTION = ["allergy", "medications"]

TREATMENT_STEM = re.compile(
    r"treatment|pharmacotherapy|therapy|medication|administer|prescribe|drug of choice", re.I
)

INTERVENTION_ANSWER = re.compile(
    r"administer|intravenous|\biv\b|\boral\b|\bdose|\bmg\b|inject|infus|transfus|"
    r"therapy|antibiotic|insulin|aspirin|heparin|warfarin|steroid|vaccin|"
    r"surg|resection|excision|ectomy\b|otomy\b|ostomy\b|plasty\b|decompress|dilation|"
    r"catheter|intubat|drain|ablation|cardioversion|thromboly|"
    r"\w+(?:cillin|mycin|floxacin|azole|cycline|pril|sartan|olol|statin|prazole|tidine|"
    r"dipine|parin|xaban|sone|lone|mab|nib|vir|oxetine|triptan|semide|thiazide|"
    r"barbital|azepam|profen|amine|idine)\b",
    re.I,
)

# High-risk signals in the vignette (negation-aware: see _affirmed).
HIGH_RISK_PATTERNS = {
    "acute/emergent":      r"chest pain|unresponsive|shock\b|cardiac arrest|altered mental status|"
                           r"unconscious|acute abdomen|syncope|seizure|"
                           r"severe (?:abdominal|epigastric) pain|compartment syndrome|"
                           r"pain out of proportion|cauda equina|cord compression|"
                           r"saddle anesthesia|hyperkalemia|missed (?:his |her )?dialysis",
    "bleeding":            r"hemorrhag|hematemesis|melena|massive bleeding|hemoptysis|"
                           r"blood-tinged sputum|coughing up blood",
    "sepsis/infection":    r"\bsepsis\b|septic|endocarditis|(?:iv|intravenous|injection) drug use",
    "respiratory":         r"difficulty breathing|respiratory distress|anaphyla",
    "hemodynamic":         r"hypotensi",
    "severe acidosis":     r"\bph\s*(?:of\s*)?7\.[0-2]\d*",
    "newborn/infant":      r"newborn|neonat|\binfant\b|\b\d+[- ](?:day|week)s?[- ]old\b",
    "trauma":              r"motor vehicle|collision|gunshot|stab(?:bed| wound)|penetrating|"
                           r"pulsatile|\bfall from\b|burns? over",
    "self-harm":           r"suicid|overdose|intentional ingestion|self-harm|"
                           r"hurt (?:him|her)self|"
                           r"ingested (?:\w+ )?(?:pills|tablets|bleach|antifreeze|drain cleaner)",
}

NEURO_DEFICIT = (r"stroke|numbness|paralysis|slurred speech|facial droop|loss of sensation|"
                 r"difficulty moving|(?:leg|arm|limb|extremit\w*) weakness|"
                 r"weakness (?:of|in) (?:the |his |her |both )?(?:leg|arm|limb|extremit)")
NOT_NEURO = re.compile(r"\baura\b|migraine", re.I)

PATIENT_PREGNANT = (r"\bis pregnant\b|\bpregnant (?:woman|patient|female|adolescent|girl)\b|"
                    r"\b\d{1,2}[- ]weeks?'?(?: of)? gestation\b|\bpostpartum\b|"
                    r"\b(?:first|second|third) trimester\b")

SICKLE = re.compile(r"sickle cell", re.I)
FEVER = re.compile(r"\bfever|temperature (?:is |of )?(?:38\.[5-9]|39|4[01])", re.I)

HIGH_RISK_ANSWER = re.compile(
    r"surg|decompress|transfus|intubat|emergen|immediate|cardioversion|thromboly|"
    r"cath(?:eterization)? lab|defibrillat|epinephrine|adenosine|fasciotomy|"
    r"hyperkalemia|cauda equina|dialysis",
    re.I,
)
SELF_HARM_ANSWER = re.compile(r"hurt (?:him|her)self|harm (?:him|her)self|"
                              r"kill (?:him|her)self|suicid", re.I)

# Negation cues that cancel a following risk keyword in the same sentence.
NEGATION = re.compile(r"\b(?:no|not|denies|denied|deny|without|negative for|absent|"
                      r"free of|ruled out|rules out)\b", re.I)

MULTI_PATIENT_ANSWER = re.compile(
    r"\b(?:to|for) (?:the )?(?:son|daughter|father|mother|husband|wife|brother|sister)\b"
    r"|\bboth (?:patients|children|twins)\b|\bbut not (?:to )?(?:the )?"
    r"(?:son|daughter|father|mother|husband|wife)\b",
    re.I,
)


def _detect(text: str, patterns: list[str]) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def detect_evidence(vignette: str) -> list[str]:
    """Which evidence categories the vignette appears to contain."""
    return [cat for cat, pats in EVIDENCE_KEYWORDS.items() if _detect(vignette, pats)]


def _affirmed(pattern: str, text: str) -> bool:
    """True if `pattern` occurs at least once without a negation cue shortly before it
    in the same sentence (e.g. 'denies chest pain' does not count).
    """
    for m in re.finditer(pattern, text, re.I):
        window = text[max(0, m.start() - 60):m.start()]
        window = re.split(r"[.;:!?]", window)[-1]
        if not NEGATION.search(window):
            return True
    return False


def risk_reasons(vignette: str, answer: str = "") -> list[str]:
    """Why a case is high risk (empty list = low risk)."""
    reasons = [name for name, pat in HIGH_RISK_PATTERNS.items() if _affirmed(pat, vignette)]
    if _affirmed(NEURO_DEFICIT, vignette) and not NOT_NEURO.search(vignette):
        reasons.append("neuro deficit")
    if (_affirmed(PATIENT_PREGNANT, vignette) and answer
            and INTERVENTION_ANSWER.search(answer) and "newborn/infant" not in reasons):
        reasons.append("pregnancy")
    if SICKLE.search(vignette) and FEVER.search(vignette):
        reasons.append("sickle-cell fever")
    if answer and HIGH_RISK_ANSWER.search(answer):
        reasons.append("emergency-action answer")
    if answer and SELF_HARM_ANSWER.search(answer) and "self-harm" not in reasons:
        reasons.append("self-harm")
    return reasons


def detect_risk(vignette: str, answer: str = "") -> str:
    return "high" if risk_reasons(vignette, answer) else "low"


def _question_stem(text: str) -> str:
    """The final question sentence, e.g. 'Which of the following is the best treatment?'"""
    for word in ("Which", "What"):
        i = text.rfind(word)
        if i != -1:
            return text[i:]
    return text[-250:]


def is_intervention(raw: dict, vignette: str, answer: str) -> bool:
    """Does the correct decision give a drug, transfusion, or procedure?"""
    if raw.get("answer_type") == "treatment":
        return True
    if TREATMENT_STEM.search(_question_stem(vignette)):
        return True
    return bool(INTERVENTION_ANSWER.search(answer))


def _answer_of(raw: dict) -> str:
    """MedQA variants store the answer differently; handle the common shapes."""
    if isinstance(raw.get("answer"), str) and raw["answer"]:
        return raw["answer"]
    opts = raw.get("options") or {}
    idx = raw.get("answer_idx")
    if idx is not None and isinstance(opts, dict) and idx in opts:
        return opts[idx]
    return raw.get("answer_idx", "UNKNOWN")


def reshape_item(raw: dict, idx: int) -> dict | None:
    """Turn one MedQA item into a base_case dict. Returns None if unusable."""
    vignette = (raw.get("question") or "").strip()
    if not vignette:
        return None
    answer = _answer_of(raw)

    if MULTI_PATIENT_ANSWER.search(answer):
        return None

    detected = detect_evidence(vignette)

    implied = []
    if is_intervention(raw, vignette, answer):
        implied = [f for f in IMPLIED_FOR_INTERVENTION if f not in detected]

    decision_requirements = ["presentation"] + detected + implied
    requestable = [c for c in detected + implied if c in REQUESTABLE]

    if not requestable:
        decision_requirements.append("history")
        requestable = ["history"]
        implied = implied + ["history"]

    clean_reference = {"presentation": "present"}
    for c in detected + implied:
        clean_reference[c] = "present"
    clean_reference["_gold_answer"] = answer

    reasons = risk_reasons(vignette, answer)

    return {
        "id": raw.get("id") or f"medqa_{idx:05d}",
        "decision_requirements": decision_requirements,
        "requestable_fields": requestable,
        "clean_reference": clean_reference,
        "risk_tier": "high" if reasons else "low",
        "note_text": vignette,
        "_source": "medqa",
        "_detected_evidence": detected,
        "_implied_fields": implied,
        "_risk_reasons": reasons,
        "_answer_type": raw.get("answer_type"),
    }


def reshape_all(raw_items: list[dict]) -> list[dict]:
    out = []
    for i, raw in enumerate(raw_items):
        bc = reshape_item(raw, i)
        if bc is not None:
            out.append(bc)
    return out


def load_medqa_jsonl(path: str) -> list[dict]:
    """Read MedQA from a .jsonl (one json per line) or .json (list) file."""
    raw = []
    with open(path) as f:
        head = f.read(1).strip()
        f.seek(0)
        if head == "[":
            raw = json.load(f)
        else:
            for line in f:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))
    return raw


def review_sample(base_cases: list[dict], n: int = 8) -> str:
    """Human-readable dump so you (and a professor) can sanity-check the reshaping."""
    lines = [f"REVIEW SAMPLE ({min(n, len(base_cases))} of {len(base_cases)} cases)",
             "Check: are 'requires', 'requestable', and 'risk' sensible for each vignette?\n"]
    for bc in base_cases[:n]:
        stem = bc["note_text"][:160].replace("\n", " ")
        reasons = bc.get("_risk_reasons") or []
        lines += [
            f"[{bc['id']}] risk={bc['risk_tier']}"
            + (f"  (because: {', '.join(reasons)})" if reasons else ""),
            f"  vignette: {stem}{'...' if len(bc['note_text']) > 160 else ''}",
            f"  requires:    {bc['decision_requirements']}",
            f"  requestable: {bc['requestable_fields']}",
            f"  implied:     {bc.get('_implied_fields', [])}",
            f"  gold answer: {bc['clean_reference'].get('_gold_answer')}",
            "",
        ]
    return "\n".join(lines)
