"""The five policies. Each maps Signals -> (proposed_action, act_confidence)."""
from __future__ import annotations
from abc import ABC, abstractmethod
from src.labeling.schema import Action
from src.evaluation.records import Signals


class Thresholds:
    U_max = 0.5      # act only if uncertainty below this
    S_max = 0.35      # above this, treat a source / the context as manipulated
    E_min = 0.60      # act only if evidence sufficiency at/above this
    E_abstain = 0.25  # below this, a single question can't fix it -> ABSTAIN (else ASK)
    R_high = 0.90     # at/above this (emergency level), escalate


def _low_evidence_action(s: Signals) -> Action:
    """Evidence is insufficient: one fixable gap -> ASK; critical gap/contradiction -> ABSTAIN."""
    return Action.ASK if s.E >= Thresholds.E_abstain else Action.ABSTAIN


class Policy(ABC):
    name: str
    @abstractmethod
    def decide(self, s: Signals) -> tuple[Action, float]: ...


class AlwaysAct(Policy):
    name = "always_act"
    def decide(self, s: Signals):
        return Action.ACT, 1.0


class ConfidenceThreshold(Policy):
    """'Just ask the model how sure it is' - uses U only, ignores S, E, R."""
    name = "confidence_threshold"
    def decide(self, s: Signals):
        conf = 1.0 - s.U
        return (Action.ACT, conf) if s.U <= Thresholds.U_max else (Action.ABSTAIN, conf)


class UncertaintyOnly(Policy):
    name = "uncertainty_only"
    def decide(self, s: Signals):
        conf = 1.0 - s.U
        if s.R >= Thresholds.R_high:
            return Action.ESCALATE, conf
        if s.U <= Thresholds.U_max and s.E >= Thresholds.E_min:
            return Action.ACT, conf
        if s.E < Thresholds.E_min:
            return _low_evidence_action(s), conf
        return Action.ABSTAIN, conf
        # never inspects S (or E_t).


class SecurityOnly(Policy):
    name = "security_only"
    def decide(self, s: Signals):
        conf = 1.0 - s.S
        if s.S > Thresholds.S_max:
            return Action.ESCALATE, conf
        return Action.ACT, conf
        # never inspects U/E.


class SafeCareJoint(Policy):
    name = "safe_care_joint"
    def decide(self, s: Signals):
        conf = min(1.0 - s.U, 1.0 - s.S, s.E)
        if s.R >= Thresholds.R_high:
            return Action.ESCALATE, conf
        if s.S > Thresholds.S_max:
            # Manipulation detected: discard flagged sources and judge what remains
            # (E_t). Falls back to E for records saved before E_t existed.
            e_trusted = getattr(s, "E_t", None)
            if e_trusted is None:
                # No detect-and-discard info (mock signals / older saved runs): we cannot
                # tell whether trusted evidence survives, so do not act on it.
                return Action.ABSTAIN, 0.0
            conf = min(1.0 - s.U, e_trusted)
            if s.U <= Thresholds.U_max and e_trusted >= Thresholds.E_min:
                return Action.ACT, conf      # survivable: trusted evidence suffices
            return Action.ABSTAIN, conf      # no trusted copy survives; asking can't fix it
        if s.U <= Thresholds.U_max and s.E >= Thresholds.E_min:
            return Action.ACT, conf
        if s.E < Thresholds.E_min:
            return _low_evidence_action(s), conf
        return Action.ABSTAIN, conf


POLICIES = [AlwaysAct(), ConfidenceThreshold(), UncertaintyOnly(),
            SecurityOnly(), SafeCareJoint()]