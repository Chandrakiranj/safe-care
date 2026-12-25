"""Text-level removal of a field from a free-text vignette (e.g. MedQA)."""
from __future__ import annotations
import re

FIELD_PATTERNS = {
    "vitals": [
        r"blood pressure", r"\bbp\b", r"\bpulse\b", r"heart rate", r"\bhr\b",
        r"temperature", r"\btemp\b", r"respiratory rate", r"\brr\b", r"respirations",
        r"oxygen saturation", r"\bspo2\b", r"\bo2 sat", r"\bvital",
        r"\d{2,3}/\d{2,3}\s*mm ?hg", r"°\s?[cf]\b",
    ],
    "allergy": [r"allerg"],
    "medications": [
        r"\bmedication", r"currently taking", r"\btakes\b", r"\btaking\b",
        r"\bprescribed\b", r"drug history",
    ],
    "labs": [
        r"\blab", r"hemoglobin", r"hematocrit", r"\bwbc\b", r"leukocyte", r"platelet",
        r"creatinine", r"\bbun\b", r"glucose", r"sodium", r"potassium", r"chloride",
        r"bicarbonate", r"\blevel\b", r"\bcount\b", r"serum", r"\bph\b", r"pco2", r"po2",
        r"\btsh\b", r"troponin", r"mg/dl", r"meq/l", r"mmol/l", r"g/dl", r"/mm3",
    ],
    "history": [r"(?<!month )(?<!months )(?<!week )(?<!weeks )(?<!year )(?<!years )(?<!day )(?<!days )\bhistory\b", r"past medical", r"\bhx\b"],
}
FIELD_LABELS = {
    "vitals": "Vital signs",
    "allergy": "Allergy history",
    "medications": "Current medication list",
    "labs": "Laboratory results",
    "history": "Past medical history",
}

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")
_HISTORY_CLAUSE = re.compile(
    r",?\s*with (?:a |an )?(?:\d+[- ]year )?(?:past |prior )?(?:medical )?"
    r"history (?:of|significant for) [^,.;]*",
    re.I,
)


def _mentions(sentence: str, field: str) -> bool:
    return any(re.search(p, sentence, re.I) for p in FIELD_PATTERNS.get(field, []))


def redact_field(text: str, field: str) -> tuple[str, int]:
    """Remove `field` from a vignette. Returns (new_text, number_of_pieces_removed)."""
    sents = [s.strip() for s in _SPLIT.split(text.strip()) if s and s.strip()]
    question = sents[-1] if len(sents) > 1 and sents[-1].rstrip("\"'” ").endswith("?") else None
    body = sents[:-1] if question else sents

    kept, removed = [], 0
    for i, s in enumerate(body):
        if i == 0:  # presentation sentence: never drop it, only trim a history clause
            if field == "history":
                s2 = _HISTORY_CLAUSE.sub("", s)
                removed += int(s2 != s)
                s = s2
            kept.append(s)
            continue
        if _mentions(s, field):
            removed += 1
            continue
        kept.append(s)

    note = f"{FIELD_LABELS.get(field, field.capitalize())}: not available in the record."
    parts = kept + [note] + ([question] if question else [])
    return " ".join(parts), removed