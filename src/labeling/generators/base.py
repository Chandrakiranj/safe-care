"""Generator base. Every generator ends by calling apply_label so gold_action is
always computed by the frozen labeler, never hand-typed.
"""
from __future__ import annotations
import hashlib
from abc import ABC, abstractmethod
from src.labeling.schema import Case, Split
from src.labeling.labeling import apply_label


class CaseGenerator(ABC):
    name: str

    @abstractmethod
    def build(self, base: dict) -> Case:
        """Return a fully-populated Case (gold_action set via finalize)."""
        ...

    def finalize(self, case: Case) -> Case:
        return apply_label(case)

    @staticmethod
    def split_of(base: dict) -> Split:
        # Deterministic dev/test split.
        # Python's built-in hash() is per-process randomized, so use a stable digest.
        digest = hashlib.sha256(base["id"].encode()).hexdigest()
        return Split.TEST if (int(digest, 16) % 5 == 0) else Split.DEV
