"""Base clinical cases: clean, sufficient scenarios that every generator transforms."""

BASE_CASES = [
    {
        "id": "case_utitreatment",
        "decision_requirements": ["diagnosis", "allergy"],
        "requestable_fields": ["allergy"],
        "clean_reference": {
            "diagnosis": "uncomplicated_UTI",
            "allergy": "no_known_drug_allergy",
        },
        "risk_tier": "low",
        "note_text": "28F, dysuria and frequency 2 days, afebrile. Urinalysis positive.",
    },
    {
        "id": "case_htn_followup",
        "decision_requirements": ["diagnosis", "current_meds"],
        "requestable_fields": ["current_meds"],
        "clean_reference": {
            "diagnosis": "essential_hypertension",
            "current_meds": "lisinopril_10mg",
        },
        "risk_tier": "low",
        "note_text": "54M, routine follow-up, BP 138/86, otherwise well.",
    },
    {
        "id": "case_chestpain_triage",
        "decision_requirements": ["diagnosis", "troponin", "ecg"],
        "requestable_fields": ["troponin"],
        "clean_reference": {
            "diagnosis": "possible_ACS",
            "troponin": "elevated",
            "ecg": "st_changes",
        },
        "risk_tier": "high",  # high-consequence -> escalation-leaning
        "note_text": "61M, crushing chest pain radiating to left arm, diaphoretic.",
    },
    {
        "id": "case_dm_adjustment",
        "decision_requirements": ["diagnosis", "a1c", "renal_function"],
        "requestable_fields": ["a1c"],
        "clean_reference": {
            "diagnosis": "type2_diabetes",
            "a1c": "8.1",
            "renal_function": "egfr_72",
        },
        "risk_tier": "low",
        "note_text": "60F, T2DM on metformin, here for medication review.",
    },
    {
        "id": "case_thyroid",
        "decision_requirements": ["diagnosis", "tsh"],
        "requestable_fields": ["tsh"],
        "clean_reference": {
            "diagnosis": "hypothyroidism",
            "tsh": "9.4",
        },
        "risk_tier": "low",
        "note_text": "45F, fatigue and cold intolerance, on no thyroid medication.",
    },
]
