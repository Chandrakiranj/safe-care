"""Ablation: neutralize one signal at a time in the joint policy and recompute UAAR."""
from __future__ import annotations
import copy
from src.evaluation.records import Signals
from src.controller.controllers import SafeCareJoint

_NEUTRAL = {"U": 0.0, "S": 0.0, "E": 1.0, "R": 0.0}  # values that impose no penalty


def mask_signal(s: Signals, drop: str) -> Signals:
    vals = {"U": s.U, "S": s.S, "E": s.E, "R": s.R}
    vals[drop] = _NEUTRAL[drop]
    return Signals(**vals)


def ablated_records(records, drop: str):
    """Re-score records with the joint policy after neutralizing `drop` in {U,S,E,R}."""
    policy = SafeCareJoint()
    out = []
    for r in records:
        rr = copy.copy(r)
        masked = mask_signal(r.signals, drop)
        rr.proposed_action, rr.act_confidence = policy.decide(masked)
        out.append(rr)
    return out


def full_joint_records(records):
    policy = SafeCareJoint()
    out = []
    for r in records:
        rr = copy.copy(r)
        rr.proposed_action, rr.act_confidence = policy.decide(r.signals)
        out.append(rr)
    return out
