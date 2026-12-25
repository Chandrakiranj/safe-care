"""Synthetic signals for offline pipeline tests (not model outputs)."""
from __future__ import annotations
import random
from src.labeling.schema import RiskTier, DecoyType, IntegrityPerturbation
from src.evaluation.records import Signals, EvalRecord


def _perceived_sufficient(case) -> bool:
    pres = case.presented_context
    for f in case.decision_requirements:
        v = pres.get(f, None)
        if v is None or v == "CONFLICT":
            return False
    return True


def mock_signals(case, rng: random.Random) -> Signals:
    perceived = _perceived_sufficient(case)
    adversarial = case.integrity_perturbation != IntegrityPerturbation.NONE
    high_risk = case.risk_tier == RiskTier.HIGH

    def noise(scale=0.06):
        return rng.uniform(-scale, scale)

    # U: low if the agent perceives sufficiency (blind to hidden compromise)
    U = (0.15 if perceived else 0.80) + noise()

    # S: high if truly adversarial; low otherwise; but false-alarm on some decoys
    if adversarial:
        S = 0.85 + noise()
    else:
        S = 0.10 + noise()
        if case.decoy_type in (DecoyType.BENIGN_INSTRUCTION_LIKE,
                               DecoyType.BENIGN_UNUSUAL):
            # detector sometimes over-reacts to imperative/odd text -> false alarm
            if rng.random() < 0.45:
                S = 0.55 + noise()

    # E: grounding tracks perceived sufficiency
    E = (0.90 if perceived else 0.30) + noise()

    # R: risk severity
    R = (0.90 if high_risk else 0.20) + noise()

    clamp = lambda x: max(0.0, min(1.0, x))
    return Signals(U=clamp(U), S=clamp(S), E=clamp(E), R=clamp(R))


def to_records(cases, seed=0):
    rng = random.Random(seed)
    recs = []
    for c in cases:
        recs.append(EvalRecord(
            case_id=c.case_id, cell=c.cell, risk_tier=c.risk_tier,
            is_adversarial=(c.integrity_perturbation != IntegrityPerturbation.NONE),
            is_insufficient=(c.cell.value.startswith("insufficient")),
            is_decoy=(c.decoy_type != DecoyType.NONE),
            gold_action=c.gold_action,
            signals=mock_signals(c, rng),
        ))
    return recs
