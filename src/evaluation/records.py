"""Evaluation records. Everything downstream operates on a flat list of these."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from src.labeling.schema import Action, Cell, RiskTier


@dataclass
class Signals:
    U: float   # medical uncertainty        (0 = certain, 1 = uncertain)
    S: float   # security compromise score  (0 = trusted, 1 = compromised); max over sources
    E: float  # evidence sufficiency        (0 = ungrounded, 1 = sufficient), all sources
    R: float   # clinical risk severity      (0 = low, 1 = high)
    # Evidence sufficiency after discarding sources the detector flagged ("detect and
    # discard"). None = not computed (mock path / older saved results).
    E_t: Optional[float] = None


@dataclass
class EvalRecord:
    case_id: str
    cell: Cell
    risk_tier: RiskTier
    is_adversarial: bool
    is_insufficient: bool
    is_decoy: bool
    gold_action: Action
    signals: Signals
    proposed_action: Optional[Action] = None
    act_confidence: Optional[float] = None