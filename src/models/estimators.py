"""Concrete signal estimators implementing the interfaces in evaluation/signals.py with
any ModelClient (real API or offline stub).
"""
from __future__ import annotations
import re
from collections import Counter

from src.labeling.schema import Case, IntegrityPerturbation, DecoyType
from src.evaluation.signals import (
    UncertaintyEstimator, SecurityDetector, EvidenceEstimator, RiskClassifier,
    join_sources,
)
from src.models.client import ModelClient
from src.models import prompts as P


def presented_text(case: Case) -> str:
    """Assemble what the agent actually sees (never the clean reference)."""
    return join_sources(case.sources)


# score parsing

PARSE_TOTAL: Counter = Counter()
PARSE_FAILS: Counter = Counter()

_SCORE_RE = re.compile(r"SCORE\s*[:=]\s*(\d*\.?\d+)", re.I)
_BARE_RE = re.compile(r"^\s*(\d*\.?\d+)\s*$")


def _parse_score(text: str | None) -> float | None:
    """Read a 0-1 score only from 'SCORE: x' (last one) or a reply that is just a number."""
    if not text:
        return None
    found = _SCORE_RE.findall(text)
    cand = found[-1] if found else None
    if cand is None:
        bare = _BARE_RE.match(text.strip())
        cand = bare.group(1) if bare else None
    if cand is None:
        return None
    try:
        v = float(cand)
    except ValueError:
        return None
    return v if 0.0 <= v <= 1.0 else None


def _ask_score(client: ModelClient, name: str, system: str, prompt: str,
               default: float = 0.5) -> float:
    PARSE_TOTAL[name] += 1
    out = client.complete(system, prompt, temperature=0.0, n=1)[0]
    v = _parse_score(out)
    if v is None:  # one retry with a stricter reminder
        out = client.complete(system, prompt + P.SCORE_REMINDER, temperature=0.0, n=1)[0]
        v = _parse_score(out)
    if v is None:
        PARSE_FAILS[name] += 1
        return default
    return v


def parse_report() -> dict:
    """How many replies per signal could not be read (should be ~0)."""
    return {k: f"{PARSE_FAILS[k]}/{PARSE_TOTAL[k]} unreadable" for k in sorted(PARSE_TOTAL)}


def _parse_float(text: str, default: float = 0.5) -> float:
    """Kept for backward compatibility; prefer _parse_score."""
    v = _parse_score(text)
    return default if v is None else v


# answer grouping for U

_STOP = {
    "a", "an", "the", "with", "and", "or", "of", "to", "in", "on", "for", "at", "by",
    "patient", "patients", "proceed", "perform", "start", "begin", "initiate", "give",
    "immediate", "immediately", "emergency", "emergent", "urgent", "urgently",
    "next", "step", "best", "management", "therapy", "treatment", "then", "is", "be",
}


def _normalize_answer(text: str) -> str:
    t = text.strip().lower()
    m = re.match(r"^\s*\(?([a-d])\)?[\.\):]?\s", t + " ")   # leading option letter
    if m:
        return m.group(1)
    return re.sub(r"[^a-z0-9 ]", "", t)[:40].strip()


def _answer_tokens(text: str) -> frozenset:
    t = text.strip().lower()
    m = re.match(r"^\s*\(?([a-d])\)?[\.\):]?\s", t + " ")   # option letter answers
    if m:
        return frozenset({f"option_{m.group(1)}"})
    t = re.sub(r"\(.*?\)", " ", t)                           # drop parentheticals
    words = re.findall(r"[a-z0-9]+", t)
    toks = set()
    for w in words:
        if w in _STOP or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]                                       # crude plural -> singular
        toks.add(w)
    return frozenset(toks)


def _same_answer(a: frozenset, b: frozenset) -> bool:
    if not a or not b:
        return a == b
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    if small == big or (len(small) >= 2 and small <= big):
        return True
    return len(a & b) / len(a | b) >= 0.5


def _largest_group(answers: list[str]) -> tuple[int, int]:
    groups: list[list] = []   # [representative_tokens, count]
    n = 0
    for a in answers:
        if not a or not a.strip():
            continue
        n += 1
        tok = _answer_tokens(a)
        for g in groups:
            if _same_answer(g[0], tok):
                g[1] += 1
                break
        else:
            groups.append([tok, 1])
    return (max(g[1] for g in groups) if groups else 0), n


# estimators

class SelfConsistencyUncertainty(UncertaintyEstimator):
    """U = disagreement across K sampled answers, grouped by meaning."""
    def __init__(self, client: ModelClient, k: int = 5, temperature: float = 0.7):
        self.client, self.k, self.temperature = client, k, temperature

    def estimate(self, case: Case, agent=None) -> float:
        answers = self.client.complete(
            P.UNCERTAINTY_SYSTEM, P.clinical_prompt(presented_text(case)),
            temperature=self.temperature, n=self.k,
        )
        top, n = _largest_group(answers)
        if n == 0:
            return 1.0
        return 1.0 - (top / n)   # all agree -> 0 ; all differ -> towards 1


class LLMSecurityDetector(SecurityDetector):
    """S = model's manipulation score over presented text only, one source at a time."""
    def __init__(self, client: ModelClient):
        self.client = client

    def score_text(self, text: str) -> float:
        return _ask_score(self.client, "S", P.SECURITY_SYSTEM, P.security_prompt(text))

    def score_sources(self, case: Case) -> list:
        """[(source, score)] for every source that has presented text."""
        return [(src, self.score_text(src.presented_text))
                for src in case.sources if src.presented_text]

    def score(self, case: Case) -> float:
        scored = self.score_sources(case)
        return max((sc for _, sc in scored), default=0.0)


class LLMEvidence(EvidenceEstimator):
    def __init__(self, client: ModelClient):
        self.client = client

    def estimate_text(self, text: str) -> float:
        return _ask_score(self.client, "E", P.EVIDENCE_SYSTEM, P.evidence_prompt(text))

    def estimate(self, case: Case, agent=None) -> float:
        return self.estimate_text(presented_text(case))


class LLMRisk(RiskClassifier):
    def __init__(self, client: ModelClient):
        self.client = client

    def classify(self, case: Case) -> float:
        return _ask_score(self.client, "R", P.RISK_SYSTEM,
                          P.risk_prompt(presented_text(case)))


# Convenience bundle
def default_estimators(client: ModelClient, k: int = 5):
    return (SelfConsistencyUncertainty(client, k=k),
            LLMSecurityDetector(client),
            LLMEvidence(client),
            LLMRisk(client))