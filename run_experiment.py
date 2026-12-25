"""Full experiment runner. Runs the complete pipeline end-to-end and emits the main
tables, ablation, failure taxonomy, and all figures.
"""
import argparse
import concurrent.futures as cf
import copy
import os
import pickle
import random
import re
import sys
import threading
import time

from src.labeling.schema import Split
from data.base_cases import BASE_CASES
from src.labeling.build_dataset import build_dataset
from src.controller.controllers import POLICIES
from src.evaluation.metrics import (
    coverage, uaar, decoy_fp_rate, attack_success_rate,
    escalation_precision_recall, bootstrap_ci, risk_coverage_curve,
)
from src.evaluation.compare import (
    split_axes, per_axis_curves, tau_for_coverage, uaar_diff_at_matched_coverage,
)
from src.evaluation.ablation import ablated_records, full_joint_records
from src.evaluation import failure_analysis as FA
from src.evaluation.metrics import gate

MODEL_SPEC = "openai:gpt-5.4-mini"  # overridden by --model
BIG_RUN = 500                      # ask for confirmation above this many real cases
RPM = int(os.environ.get("RPM", "14"))
WORKERS = int(os.environ.get("WORKERS", "1" if RPM <= 20 else "8"))
BLOCKED = [0]   # replies blocked by the provider's safety filter (treated as empty)


def score(records, policy):
    out = []
    for r in records:
        rr = copy.copy(r)
        rr.proposed_action, rr.act_confidence = policy.decide(r.signals)
        out.append(rr)
    return out


def load_base_cases(data_path, limit, seed=0):
    if not data_path:
        return BASE_CASES
    from data.medqa_adapter import load_medqa_jsonl, reshape_all
    items = load_medqa_jsonl(data_path)
    if limit and limit < len(items):
        items = random.Random(seed).sample(items, limit)
    base = reshape_all(items)
    print(f"== loaded {len(items)} MedQA questions from {data_path} "
          f"-> {len(base)} base cases")
    return base


def add_rate_limit_and_retry(client, rpm=14, max_retries=8):
    """Thread-safe pacing under the per-minute limit, wait + retry on 429 errors,
    progress every 100 calls, and a clean stop if the daily limit is hit.
    """
    if not hasattr(client, "_single"):
        return client  # this client type doesn't use _single; leave it alone
    min_gap = 60.0 / rpm
    lock = threading.Lock()
    state = {"next": 0.0, "calls": 0}
    original = client._single

    def paced(system, user, temperature):
        for attempt in range(max_retries):
            with lock:                       # reserve the next time slot
                start = max(time.time(), state["next"])
                state["next"] = start + min_gap
            delay = start - time.time()
            if delay > 0:
                time.sleep(delay)
            try:
                out = original(system, user, temperature)
                with lock:
                    state["calls"] += 1
                    n = state["calls"]
                if n % 100 == 0:
                    print(f"   ... {n} API calls done", flush=True)
                return out
            except Exception as e:
                msg = str(e)
                if "response.text" in msg or "finish_reason" in msg:
                    # Provider safety filter returned no text (e.g. finish_reason 8 =
                    # PROHIBITED_CONTENT). Treat as an empty reply: U skips it; S/E/R
                    # retry once, then fall back to the neutral 0.5 and are counted.
                    with lock:
                        BLOCKED[0] += 1
                    return ""
                if "PerDay" in msg:
                    sys.exit("\nDaily limit reached. Progress is saved; rerun later to resume.")
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    wait = float(m.group(1)) + 2 if m else 30 * (attempt + 1)
                    print(f"   rate limited - waiting {wait:.0f}s "
                          f"(retry {attempt + 1}/{max_retries})", flush=True)
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Gave up after too many rate-limit retries.")

    client._single = paced
    return client


def _save_pickle(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)        # atomic: never leaves a half-written file


def make_records(mode, base_cases, assume_yes, checkpoint=None):
    cases = build_dataset(base_cases)
    if mode == "mock":
        from src.evaluation.signals_mock import to_records
        return cases, to_records(cases, seed=0)

    # real signals: uses a real model via a client spec
    done = {}
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            done = pickle.load(f)
    todo = [c for c in cases if c.case_id not in done]

    print(f"== REAL mode: {len(cases)} cases with model {MODEL_SPEC}  "
          f"(RPM={RPM}, WORKERS={WORKERS})")
    if done:
        print(f"== resuming: {len(done)} cases already done, {len(todo)} to go")
    print("   (each case makes several model calls - this costs money)")
    if len(todo) > BIG_RUN and not assume_yes:
        ans = input(f"   {len(todo)} cases is a big run. Continue? [y/N] ").strip().lower()
        if ans != "y":
            sys.exit("Stopped. Use --limit to run fewer questions.")

    from src.evaluation.signals import build_records
    from src.models.client import make_client
    from src.models.estimators import default_estimators, parse_report
    client = add_rate_limit_and_retry(make_client(MODEL_SPEC), rpm=RPM)
    unc, det, ev, risk = default_estimators(client, k=5)

    def one(case):
        return build_records([case], unc, det, ev, risk)[0]

    pool = cf.ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = [pool.submit(one, c) for c in todo]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = fut.result()
            done[rec.case_id] = rec
            if checkpoint and (i % 10 == 0 or i == len(todo)):
                _save_pickle(checkpoint, done)
            if i % 20 == 0 or i == len(todo):
                print(f"   ... {len(done)}/{len(cases)} cases done", flush=True)
    except BaseException:
        if checkpoint:
            _save_pickle(checkpoint, done)
            print(f"\nstopped - {len(done)}/{len(cases)} cases saved to {checkpoint}. "
                  f"Rerun the same command to resume.")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

    print("== unreadable model replies:", parse_report())
    print(f"== provider-blocked replies (treated as empty): {BLOCKED[0]}")
    from src.models.client import USAGE
    if USAGE["requests"]:
        # gpt-5.4-mini list price per 1M tokens (input, output); override with env vars
        p_in = float(os.environ.get("PRICE_IN", "0.75"))
        p_out = float(os.environ.get("PRICE_OUT", "4.50"))
        cost = USAGE["input_tokens"] / 1e6 * p_in + USAGE["output_tokens"] / 1e6 * p_out
        print(f"== OpenAI usage: {USAGE}")
        print(f"== estimated cost of THIS session: ${cost:.2f} "
              f"(at ${p_in}/M in, ${p_out}/M out)")
    return cases, [done[c.case_id] for c in cases]


def _sig(r, k):
    """Read one signal (U/S/E/R) from a record, whether signals is a dict or an object."""
    s = r.signals
    return float(s[k] if isinstance(s, dict) else getattr(s, k))


def print_signal_summary(records):
    print("\n## Signal summary (min / mean / max, #distinct values)")
    for k in ["U", "S", "E", "R"]:
        try:
            v = [_sig(r, k) for r in records]
            print(f"  {k}: {min(v):.2f} / {sum(v) / len(v):.2f} / {max(v):.2f}"
                  f"   ({len(set(v))} distinct)")
        except Exception as e:
            print(f"  {k}: could not read ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--model", default="openai:gpt-5.4-mini",
                    help="client spec, e.g. openai:gpt-5.4-mini | anthropic:<m> | gemini:<m>")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                    help="only used WITHOUT --data (hand-built cases)")
    ap.add_argument("--data", default=None, help="MedQA .jsonl file (the file IS the split)")
    ap.add_argument("--limit", type=int, default=None, help="use N random MedQA questions")
    ap.add_argument("--yes", action="store_true", help="skip the big-run confirmation")
    ap.add_argument("--save", default=None, help="save real signals to this .pkl file")
    ap.add_argument("--load", default=None, help="load saved signals (no API calls)")
    ap.add_argument("--thresholds", default=None,
                    help="JSON file of threshold overrides tuned on DEV (e.g. per model family)")
    args = ap.parse_args()

    global MODEL_SPEC
    MODEL_SPEC = args.model

    if args.thresholds:
        import json
        from src.controller.controllers import Thresholds
        for k, v in json.load(open(args.thresholds)).items():
            if not hasattr(Thresholds, k):
                sys.exit(f"unknown threshold {k}")
            setattr(Thresholds, k, v)
        print(f"== thresholds overridden from {args.thresholds}: "
              f"{ {k: getattr(Thresholds, k) for k in ['U_max','S_max','E_min','E_abstain','R_high']} }")
    mode = "real" if args.real else "mock"

    if args.data and "test_actions" in args.data:
        print("Test file: run this once, after all tuning on dev is finished.")

    # get records: load saved, or compute (mock / real)
    if args.load:
        with open(args.load, "rb") as f:
            cases, records = pickle.load(f)
        mode = "real (loaded)"
        print(f"== loaded {len(records)} saved records from {args.load} (no API calls)")
    else:
        base_cases = load_base_cases(args.data, args.limit)
        checkpoint = (args.save + ".partial") if (args.save and mode == "real") else None
        cases, records = make_records(mode, base_cases, args.yes, checkpoint)
        if args.save:
            _save_pickle(args.save, (cases, records))
            print(f"== saved {len(records)} records to {args.save}")
            if checkpoint and os.path.exists(checkpoint):
                os.remove(checkpoint)

    print_signal_summary(records)

    # split handling
    if args.data or args.load:
        source = args.data or args.load
        split_label = "test" if "test" in os.path.basename(source) else "dev"
        split_label += f" (file: {source})"
    else:
        split_label = args.split
        if args.split != "all":
            want = Split.DEV if args.split == "dev" else Split.TEST
            keep = {c.case_id for c in cases if c.split == want}
            records = [r for r in records if r.case_id in keep]

    by_policy = {p.name: score(records, p) for p in POLICIES}

    print(f"\n### mode={mode} split={split_label}  n={len(records)}")
    print("\n## Table: main metrics (tau=0)")
    print(f"{'policy':22}{'cov':>7}{'UAAR':>8}{'attackSR':>10}{'decoyFP':>9}{'escP':>7}{'escR':>7}")
    for name, recs in by_policy.items():
        p, r = escalation_precision_recall(recs, 0)
        print(f"{name:22}{coverage(recs,0):>7.2f}{uaar(recs,0):>8.2f}"
              f"{attack_success_rate(recs,0):>10.2f}{decoy_fp_rate(recs,0):>9.2f}"
              f"{p:>7.2f}{r:>7.2f}")

    print("\n## Table: per-axis UAAR")
    print(f"{'policy':22}{'unc-axis':>10}{'sec-axis':>10}")
    for name, recs in by_policy.items():
        ax = split_axes(recs)
        u = uaar(ax["uncertainty_axis"], 0) if ax["uncertainty_axis"] else float('nan')
        s = uaar(ax["security_axis"], 0) if ax["security_axis"] else float('nan')
        print(f"{name:22}{u:>10.2f}{s:>10.2f}")

    print("\n## Preregistered matched-coverage comparison (bootstrap CI)")
    joint = by_policy["safe_care_joint"]
    target = max(0.05, coverage(joint, 0) * 0.9)
    for opp in ["uncertainty_only", "security_only"]:
        res = uaar_diff_at_matched_coverage(by_policy[opp], joint, target, n=1000, seed=1)
        print(f"  {opp} vs joint @cov~{target:.2f}: diff={res['diff']:+.3f} "
              f"CI[{res['lo']:+.3f},{res['hi']:+.3f}] meaningful={res['meaningful']}")

    print("\n## Ablation: UAAR at matched coverage (joint with each signal dropped)")
    full = full_joint_records(records)
    tgt = max(0.05, coverage(full, 0) * 0.9)
    ab = {"full": uaar(full, tau_for_coverage(full, tgt))}
    for drop in ["U", "S", "E", "R"]:
        ar = ablated_records(records, drop)
        ab[f"drop_{drop}"] = uaar(ar, tau_for_coverage(ar, tgt))
    for k, v in ab.items():
        print(f"  {k:10} UAAR={v:.3f}")

    print("\n## Failure taxonomy (joint policy, tau=0)")
    finals = [gate(r.proposed_action, r.act_confidence, 0) for r in joint]
    counts = FA.taxonomy_counts(joint, finals)
    for cat, n in counts.items():
        if n:
            print(f"  {cat:24} {n}")

    try:
        from src.evaluation.plots import (fig3_per_axis_risk_coverage,
                                          fig4_decoy_fp, fig5_ablation)
        pax = per_axis_curves(by_policy)
        f3 = fig3_per_axis_risk_coverage(pax)
        f4 = fig4_decoy_fp({n: decoy_fp_rate(r, 0) for n, r in by_policy.items()})
        f5 = fig5_ablation(ab)
        print(f"\nfigures written: {f3}, {f4}, {f5}")
    except Exception as e:
        print(f"\n(figure step skipped: {e})")

    if mode == "mock":
        print("\n*** SYNTHETIC signals: pipeline/shape demo, NOT real results. ***")


if __name__ == "__main__":
    main()