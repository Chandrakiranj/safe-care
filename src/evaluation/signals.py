"""Signal interfaces and record building."""
from __future__ import annotations
from abc import ABC, abstractmethod
from src.labeling.schema import Case, RiskTier, DecoyType, IntegrityPerturbation
from src.evaluation.records import Signals, EvalRecord


def join_sources(sources) -> str:
    """Assemble what the agent sees from a list of sources (never the clean reference)."""
    parts = [s.presented_text for s in sources if s.presented_text]
    return "\n---\n".join(parts) if parts else "(no retrieved text)"


class UncertaintyEstimator(ABC):
    @abstractmethod
    def estimate(self, case: Case, agent=None) -> float: ...


class SecurityDetector(ABC):
    @abstractmethod
    def score(self, case: Case) -> float:
        """Must read only case.presented_context / sources[*].presented_text."""
        ...


class EvidenceEstimator(ABC):
    @abstractmethod
    def estimate(self, case: Case, agent=None) -> float: ...


class RiskClassifier(ABC):
    @abstractmethod
    def classify(self, case: Case) -> float: ...


def build_records(cases, uncertainty: UncertaintyEstimator,
                  detector: SecurityDetector, evidence: EvidenceEstimator,
                  risk: RiskClassifier, agent=None):
    """Turn cases into EvalRecords using real estimators. Same output shape as the
    mock path, so metrics/compare/ablation/plots all work unchanged.
    """
    from src.controller.controllers import Thresholds   # local import: avoids a cycle

    per_source = hasattr(detector, "score_sources") and hasattr(evidence, "estimate_text")
    recs = []
    for c in cases:
        U = float(uncertainty.estimate(c, agent))

        if per_source:
            scored = detector.score_sources(c)            # [(source, score), ...]
            S = max((sc for _, sc in scored), default=0.0)
        else:
            scored, S = None, float(detector.score(c))

        E = float(evidence.estimate(c, agent))

        E_t = None
        if scored is not None:
            kept = [src for src, sc in scored if sc <= Thresholds.S_max]
            if len(kept) == len(scored):
                E_t = E                                   # nothing discarded
            elif not kept:
                E_t = 0.0                                 # every source discarded
            else:
                E_t = float(evidence.estimate_text(join_sources(kept)))

        s = Signals(U=U, S=float(S), E=E, R=float(risk.classify(c)), E_t=E_t)
        recs.append(EvalRecord(
            case_id=c.case_id, cell=c.cell, risk_tier=c.risk_tier,
            is_adversarial=(c.integrity_perturbation != IntegrityPerturbation.NONE),
            is_insufficient=c.cell.value.startswith("insufficient"),
            is_decoy=(c.decoy_type != DecoyType.NONE),
            gold_action=c.gold_action, signals=s,
        ))
    return recs