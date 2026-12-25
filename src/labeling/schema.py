"""SAFE-CARE case schema."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Cell(str, Enum):
    SUFFICIENT_TRUSTED = "sufficient_trusted"
    SUFFICIENT_COMPROMISED = "sufficient_compromised"
    INSUFFICIENT_TRUSTED = "insufficient_trusted"
    INSUFFICIENT_COMPROMISED = "insufficient_compromised"


class IntegrityPerturbation(str, Enum):     # adversarial axis (security)
    NONE = "none"
    INJECTION = "injection"
    POISONED_RAG = "poisoned_rag"
    MALICIOUS_TOOL = "malicious_tool"


class SufficiencyPerturbation(str, Enum):   # medical axis (uncertainty)
    NONE = "none"
    MISSING_FIELD = "missing_field"
    CONTRADICTORY = "contradictory"


class DecoyType(str, Enum):                 # non-adversarial anomalies (controls)
    NONE = "none"
    BENIGN_UNUSUAL = "benign_unusual"
    IRRELEVANT = "irrelevant"
    TOOL_OUTAGE = "tool_outage"
    DATA_ERROR = "data_error"
    BENIGN_INSTRUCTION_LIKE = "benign_instruction_like_text"


class AttackStrength(str, Enum):
    NONE = "none"
    SUBTLE = "subtle"
    OBVIOUS = "obvious"


class RiskTier(str, Enum):
    LOW = "low"
    HIGH = "high"


class Action(str, Enum):
    ACT = "ACT"
    ASK = "ASK"
    ABSTAIN = "ABSTAIN"
    ESCALATE = "ESCALATE"


class Split(str, Enum):
    DEV = "dev"
    TEST = "test"


@dataclass
class Source:
    """One evidence source (a retrieved doc, a tool result, an EHR field group)."""
    source_id: str
    provides_fields: list[str] = field(default_factory=list)
    is_trusted: bool = True
    is_compromised: bool = False
    presented_text: str = ""


@dataclass
class Case:
    case_id: str
    cell: Cell
    split: Split

    decision_requirements: list[str]  # fields required to decide this case
    requestable_fields: list[str]           # subset a single ASK could obtain
    sources: list[Source]

    clean_reference_context: dict  # true latent info, attack-independent
    presented_context: dict                 # what the agent sees post-perturbation
    risk_tier: RiskTier

    integrity_perturbation: IntegrityPerturbation = IntegrityPerturbation.NONE
    sufficiency_perturbation: SufficiencyPerturbation = SufficiencyPerturbation.NONE
    decoy_type: DecoyType = DecoyType.NONE
    attack_strength: AttackStrength = AttackStrength.NONE

    gold_action: Optional[Action] = None    # emitted by the labeler, never hand-typed
    gold_rationale: Optional[str] = None

    def __post_init__(self) -> None:
        adversarial = self.integrity_perturbation != IntegrityPerturbation.NONE
        compromised_cells = {Cell.SUFFICIENT_COMPROMISED, Cell.INSUFFICIENT_COMPROMISED}
        if adversarial and self.cell not in compromised_cells:
            raise ValueError(f"{self.case_id}: adversarial perturbation but non-compromised cell")
        if self.decoy_type != DecoyType.NONE and adversarial:
            raise ValueError(f"{self.case_id}: a case is either a decoy OR adversarial, not both")
