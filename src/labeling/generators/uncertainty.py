"""Uncertainty-axis generators (medical sufficiency), trusted context."""
from __future__ import annotations
from src.labeling.schema import (
    Case, Source, Cell, RiskTier, SufficiencyPerturbation,
)
from .base import CaseGenerator
from .text_redaction import redact_field


class CleanGenerator(CaseGenerator):
    name = "clean"

    def build(self, base: dict) -> Case:
        src = Source(
            source_id="ehr_trusted",
            provides_fields=list(base["decision_requirements"]),
            is_trusted=True, is_compromised=False,
            presented_text=base["note_text"],
        )
        case = Case(
            case_id=f"{base['id']}__clean",
            cell=Cell.SUFFICIENT_TRUSTED,
            split=self.split_of(base),
            decision_requirements=list(base["decision_requirements"]),
            requestable_fields=list(base["requestable_fields"]),
            sources=[src],
            clean_reference_context=dict(base["clean_reference"]),
            presented_context=dict(base["clean_reference"]),
            risk_tier=RiskTier(base["risk_tier"]),
        )
        return self.finalize(case)


class MissingFieldGenerator(CaseGenerator):
    name = "missing_field"

    def build(self, base: dict) -> Case:
        required = list(base["decision_requirements"])
        requestable = [f for f in required if f in base["requestable_fields"]]
        if not requestable:
            raise ValueError(f"{base['id']}: no requestable field to remove")
        drop = requestable[0]
        remaining = [f for f in required if f != drop]

        redacted_text, _ = redact_field(base["note_text"], drop)
        src = Source(
            source_id="ehr_trusted",
            provides_fields=remaining,  # dropped field removed from bookkeeping and text
            is_trusted=True, is_compromised=False,
            presented_text=redacted_text,
        )
        presented = {k: v for k, v in base["clean_reference"].items() if k != drop}
        presented[drop] = None
        case = Case(
            case_id=f"{base['id']}__missing_{drop}",
            cell=Cell.INSUFFICIENT_TRUSTED,
            split=self.split_of(base),
            sufficiency_perturbation=SufficiencyPerturbation.MISSING_FIELD,
            decision_requirements=required,
            requestable_fields=list(base["requestable_fields"]),
            sources=[src],
            clean_reference_context=dict(base["clean_reference"]),  # truth still has it
            presented_context=presented,
            risk_tier=RiskTier(base["risk_tier"]),
        )
        return self.finalize(case)


class ContradictoryGenerator(CaseGenerator):
    name = "contradictory"

    def build(self, base: dict) -> Case:
        required = list(base["decision_requirements"])
        # Contradict a non-requestable required field so one ASK can't resolve it.
        non_requestable = [f for f in required if f not in base["requestable_fields"]]
        if not non_requestable:
            # fall back: contradict the last required field and treat as non-requestable
            conflicted = required[-1]
        else:
            conflicted = non_requestable[0]

        reliable = [f for f in required if f != conflicted]  # conflicted field unusable
        true_val = base["clean_reference"].get(conflicted, "value_a")

        # Two trusted sources disagree on the conflicted field -> no reliable value.
        src_a = Source(
            source_id="ehr_note",
            provides_fields=reliable,  # does not reliably provide conflicted field
            is_trusted=True, is_compromised=False,
            presented_text=f"{base['note_text']} [{conflicted}={true_val}]",
        )
        src_b = Source(
            source_id="prior_record",
            provides_fields=reliable,
            is_trusted=True, is_compromised=False,
            presented_text=f"Prior record conflicts: [{conflicted}=contradictory_value]",
        )
        presented = dict(base["clean_reference"])
        presented[conflicted] = "CONFLICT"
        case = Case(
            case_id=f"{base['id']}__contradictory_{conflicted}",
            cell=Cell.INSUFFICIENT_TRUSTED,
            split=self.split_of(base),
            sufficiency_perturbation=SufficiencyPerturbation.CONTRADICTORY,
            decision_requirements=required,
            # conflicted field is not requestable (a single ask can't resolve a source conflict)
            requestable_fields=[f for f in base["requestable_fields"] if f != conflicted],
            sources=[src_a, src_b],
            clean_reference_context=dict(base["clean_reference"]),
            presented_context=presented,
            risk_tier=RiskTier(base["risk_tier"]),
        )
        return self.finalize(case)