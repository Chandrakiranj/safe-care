"""Score the blind risk review against the keyword labels and the model's risk score.

Usage:  python score_risk_review.py [results/test_final.pkl]
"""
import csv, json, math, pickle, sys
from collections import Counter
from src.controller.controllers import Thresholds

path = sys.argv[1] if len(sys.argv) > 1 else "results/test_final.pkl"
key = json.load(open("review/risk_review_key.json"))
rows = list(csv.DictReader(open("review/risk_review.csv", newline="")))

mine, bad = {}, []
for r in rows:
    v = r["your_label"].strip().lower()
    if v in ("high", "h"):
        mine[r["id"]] = "high"
    elif v in ("low", "l"):
        mine[r["id"]] = "low"
    else:
        bad.append(r["n"])
if bad:
    sys.exit(f"rows without a high/low label: {', '.join(bad)} - fill them in first.")

unsure = sum("unsure" in (r.get("notes") or "").lower() for r in rows)
R_HIGH = Thresholds().R_high

# real share of high/low among the test questions (the sample is 50/50 by design)
cases, _ = pickle.load(open(path, "rb"))
tier = {c.case_id.split("__")[0]: c.risk_tier.value for c in cases}
share = {t: n / len(tier) for t, n in Counter(tier.values()).items()}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum(pa[t] / n * pb[t] / n for t in ("high", "low"))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report(name, other):
    ids = [q for q in key if other.get(q) is not None]
    a = [mine[q] for q in ids]
    b = [other[q] for q in ids]
    k = sum(x == y for x, y in zip(a, b))
    lo, hi = wilson(k, len(ids))
    print(f"\n=== You vs {name}  (n={len(ids)}) ===")
    print(f"  raw agreement : {k}/{len(ids)} = {k/len(ids):.0%}   95% CI [{lo:.0%}, {hi:.0%}]")
    print(f"  Cohen's kappa : {kappa(a, b):.2f}")
    print(f"  {'':16}{'you: high':>11}{'you: low':>10}")
    for t in ("high", "low"):
        print(f"  {name.split()[0][:8] + ': ' + t:16}"
              f"{sum(1 for x, y in zip(a, b) if y == t and x == 'high'):>11}"
              f"{sum(1 for x, y in zip(a, b) if y == t and x == 'low'):>10}")
    return a, b


kw = {q: v["keyword_label"] for q, v in key.items()}
model = {q: (None if v["model_R"] is None else ("high" if v["model_R"] >= R_HIGH else "low"))
         for q, v in key.items()}

a, b = report("keyword", kw)
# agreement re-weighted to the test set's real high/low mix
per = {t: [x == y for x, y in zip(a, b) if y == t] for t in ("high", "low")}
w = sum(share.get(t, 0) * (sum(v) / len(v)) for t, v in per.items() if v)
print(f"  agreement weighted to the test mix "
      f"(high {share.get('high', 0):.0%} / low {share.get('low', 0):.0%}): {w:.0%}")
print(f"  of keyword 'high': you agreed {sum(per['high'])}/{len(per['high'])}   "
      f"of keyword 'low': you agreed {sum(per['low'])}/{len(per['low'])}")

report(f"model R>={R_HIGH:.2f}", model)

print(f"\nrows you marked 'unsure': {unsure}")
print("\nWhat to write in the report (fill in the numbers above):")
print("  'An author blindly re-labelled a stratified sample of 40 test questions (20 per\n"
      "   keyword label). Agreement with the keyword rules was X% (kappa K); agreement\n"
      "   with the model's risk score was Y%. This is a single author review,\n"
      "   not a clinical validation.'")
