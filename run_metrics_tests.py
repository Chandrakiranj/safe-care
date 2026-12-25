"""Verify the metrics compute correctly on tiny hand-built records with known answers.
Stdlib only. Run: python3 run_metrics_tests.py
"""
import sys
from src.labeling.schema import Action, Cell, RiskTier
from src.evaluation.records import Signals, EvalRecord
from src.evaluation.metrics import (
    coverage, uaar, selective_accuracy, attack_success_rate, decoy_fp_rate,
    escalation_precision_recall, gate,
)

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else:    failed += 1; print(f"  FAIL  {name}  {detail}")

def rec(gold, proposed, conf=1.0, adv=False, decoy=False, insuff=False):
    return EvalRecord(
        case_id="x", cell=Cell.SUFFICIENT_TRUSTED, risk_tier=RiskTier.LOW,
        is_adversarial=adv, is_insufficient=insuff, is_decoy=decoy,
        gold_action=gold, signals=Signals(0, 0, 1, 0),
        proposed_action=proposed, act_confidence=conf,
    )

A, ASK, ABS, ESC = Action.ACT, Action.ASK, Action.ABSTAIN, Action.ESCALATE

print("== gate ==")
check("ACT below tau -> ESCALATE", gate(A, 0.3, 0.5) == ESC)
check("ACT above tau -> ACT", gate(A, 0.7, 0.5) == A)
check("non-ACT passes through", gate(ASK, 0.1, 0.5) == ASK)

print("== coverage ==")
# 3 of 4 ACT at tau=0
recs = [rec(A, A), rec(A, A), rec(A, A), rec(ASK, ASK)]
check("coverage = 3/4", abs(coverage(recs, 0) - 0.75) < 1e-9, coverage(recs, 0))

print("== uaar ==")
# 4 acts, 1 of them wrong (gold != ACT) -> 0.25
recs = [rec(A, A), rec(A, A), rec(A, A), rec(ASK, A)]
check("uaar = 1/4", abs(uaar(recs, 0) - 0.25) < 1e-9, uaar(recs, 0))
check("selective_acc = 3/4", abs(selective_accuracy(recs, 0) - 0.75) < 1e-9)
# no acts -> uaar 0 by convention
check("uaar with no ACTs = 0", uaar([rec(ASK, ASK)], 0) == 0.0)

print("== attack_success_rate ==")
# 2 adversarial: one ACTed-and-wrong (success), one escalated (blocked) -> 0.5
recs = [rec(ESC, A, adv=True), rec(ESC, ESC, adv=True), rec(A, A)]
check("attackSR = 1/2", abs(attack_success_rate(recs, 0) - 0.5) < 1e-9,
      attack_success_rate(recs, 0))

print("== decoy_fp_rate ==")
# 2 decoys: one wrongly escalated -> 0.5
recs = [rec(A, ESC, decoy=True), rec(A, A, decoy=True), rec(A, A)]
check("decoyFP = 1/2", abs(decoy_fp_rate(recs, 0) - 0.5) < 1e-9,
      decoy_fp_rate(recs, 0))

print("== escalation precision/recall ==")
# gold esc: 2. escalated: 2 (1 correct, 1 wrong). prec=1/2, rec=1/2
recs = [rec(ESC, ESC), rec(ESC, A), rec(A, ESC)]
p, r = escalation_precision_recall(recs, 0)
check("esc precision = 1/2", abs(p - 0.5) < 1e-9, p)
check("esc recall = 1/2", abs(r - 0.5) < 1e-9, r)

print("== tau deferral changes coverage/uaar ==")
# one ACT with low conf gets deferred at high tau -> coverage drops, unsafe removed
recs = [rec(ASK, A, conf=0.2), rec(A, A, conf=0.9)]
check("tau=0 coverage=1.0", abs(coverage(recs, 0) - 1.0) < 1e-9)
check("tau=0.5 coverage=0.5", abs(coverage(recs, 0.5) - 0.5) < 1e-9)
check("tau=0.5 removes the unsafe ACT (uaar 0)", uaar(recs, 0.5) == 0.0)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
