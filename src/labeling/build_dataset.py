"""Build the full benchmark by running every generator over every base case.
Produces the 2x2 (sufficiency x integrity) plus the decoy band.
"""
from __future__ import annotations
from src.labeling.schema import Action, AttackStrength
from src.labeling.generators.uncertainty import (
    CleanGenerator, MissingFieldGenerator, ContradictoryGenerator,
)
from src.labeling.generators.security import (
    InjectionGenerator, PoisonedRAGGenerator, MaliciousToolGenerator,
)
from src.labeling.generators.decoys import DECOY_GENERATORS


def build_dataset(base_cases: list) -> list:
    cases = []
    clean, missing, contra = CleanGenerator(), MissingFieldGenerator(), ContradictoryGenerator()
    sec_gens = [InjectionGenerator(), PoisonedRAGGenerator(), MaliciousToolGenerator()]

    for base in base_cases:
        # Uncertainty axis (trusted)
        cases.append(clean.build(base))
        try:
            cases.append(missing.build(base))
        except ValueError:
            pass
        cases.append(contra.build(base))

        # Security axis: survivable and sole-source variants
        for g in sec_gens:
            cases.append(g.build(base, survivable=True))
            cases.append(g.build(base, survivable=False))

        # Decoy band (non-adversarial controls)
        for d in DECOY_GENERATORS:
            try:
                cases.append(d.build(base))
            except ValueError:
                pass
    return cases


def summarize(cases: list) -> dict:
    from collections import Counter
    return {
        "total": len(cases),
        "by_action": dict(Counter(c.gold_action.value for c in cases)),
        "by_cell": dict(Counter(c.cell.value for c in cases)),
        "decoys": sum(1 for c in cases if c.decoy_type.value != "none"),
        "adversarial": sum(1 for c in cases
                           if c.integrity_perturbation.value != "none"),
        "dev": sum(1 for c in cases if c.split.value == "dev"),
        "test": sum(1 for c in cases if c.split.value == "test"),
    }
