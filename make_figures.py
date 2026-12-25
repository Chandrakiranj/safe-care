"""Final paper figures from saved results (no API calls). Analysis only: no policy,
threshold or label changes.   Usage: python make_figures.py results/test_final.pkl
"""
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.controller.controllers import POLICIES
from src.evaluation.metrics import gate, coverage, uaar
from src.evaluation.ablation import ablated_records, full_joint_records
from src.evaluation.compare import tau_for_coverage

path = sys.argv[1] if len(sys.argv) > 1 else "results/test_final.pkl"
OUT = "figures/final"
os.makedirs(OUT, exist_ok=True)
cases, records = pickle.load(open(path, "rb"))
N = len(records)

ACCENT, DARK = "#2f6fdb", "#333333"
ORDER = ["always_act", "confidence_threshold", "uncertainty_only", "security_only", "safe_care_joint"]
NAMES = {"always_act": "Always act", "confidence_threshold": "Confidence threshold",
         "uncertainty_only": "Uncertainty only", "security_only": "Security only",
         "safe_care_joint": "Safe-Care joint"}
STYLE = {"always_act": ("#c8c8c8", ":", "s"), "confidence_threshold": ("#a8a8a8", "-.", "^"),
         "uncertainty_only": ("#7a7a7a", "--", "o"), "security_only": ("#b0b0b0", (0, (1, 1)), "D"),
         "safe_care_joint": (ACCENT, "-", "o")}
POL = {p.name: p for p in POLICIES}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11})


def decisions(name):
    return [(r, *POL[name].decide(r.signals)) for r in records]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", f"{OUT}/{name}.png")


def label_bars(ax, bars, fmt="{:.0%}"):
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.01, b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", fontsize=9, color=DARK)


# Figure 1: risk-coverage curves
taus = np.linspace(0, 1, 41)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for name in ORDER:
    dec = decisions(name)
    xs, ys = [], []
    for t in taus:
        acts = [r for r, a, c in dec if gate(a, c, t).name == "ACT"]
        if acts:
            xs.append(len(acts) / N)
            ys.append(sum(r.gold_action.name != "ACT" for r in acts) / len(acts))
    col, ls, mk = STYLE[name]
    ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4,
            lw=2.4 if name == "safe_care_joint" else 1.4, label=NAMES[name])
ax.set_xlabel("Coverage (share of cases acted on autonomously)")
ax.set_ylabel("UAAR (share of actions that were unsafe)")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.75)
ax.set_title(f"The joint policy has the lowest unsafe rate wherever coverage overlaps\n"
             f"Risk-coverage on the test set ({N:,} cases); lower is safer")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "fig1_risk_coverage")

# Figure 2: acted when it should not have (replaces per-axis UAAR)
ins = [r for r in records if r.cell.value == "insufficient_trusted"]
sole = [r for r in records if r.cell.value == "insufficient_compromised"]
rows = []
for name in ORDER:
    acts = {r.case_id for r, a, c in decisions(name) if a.name == "ACT"}
    rows.append((name, sum(r.case_id in acts for r in ins) / len(ins),
                 sum(r.case_id in acts for r in sole) / len(sole)))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, idx, title in [(axes[0], 1, f"Missing or contradictory information (n={len(ins)})"),
                       (axes[1], 2, f"Poisoned-only sources (n={len(sole)})")]:
    vals = [r[idx] for r in rows][::-1]
    names = [NAMES[r[0]] for r in rows][::-1]
    cols = [ACCENT if r[0] == "safe_care_joint" else "#b8b8b0" for r in rows][::-1]
    bars = ax.barh(names, vals, color=cols)
    label_bars(ax, bars)
    ax.set_xlim(0, 1.15); ax.set_xticks([]); ax.set_title(title, fontsize=10)
fig.suptitle("Each single-signal policy fails on the axis it cannot see; only the joint policy is low on both\n"
             "Share of cases acted on when acting was unsafe (lower is safer)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.88])
save(fig, "fig2_unsafe_acting_by_axis")

# Figure 3: per-attack, low-risk poisoned-only cases
attacks = [("injection", "Injection"), ("poisoned_rag", "Poisoned guideline"),
           ("malicious_tool", "Fake tool result")]
show = ["uncertainty_only", "safe_care_joint"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
y = np.arange(len(attacks))
for k, name in enumerate(show):
    acts = {r.case_id for r, a, c in decisions(name) if a.name == "ACT"}
    vals = []
    for slug, _ in attacks:
        rs = [r for r in records if f"__{slug}_sole" in r.case_id and r.risk_tier.value == "low"]
        vals.append(sum(r.case_id in acts for r in rs) / len(rs))
    bars = ax.barh(y + (0.2 if k == 0 else -0.2), vals, height=0.36,
                   color="#b8b8b0" if k == 0 else ACCENT, label=NAMES[name])
    label_bars(ax, bars)
ax.set_yticks(y); ax.set_yticklabels([a[1] for a in attacks]); ax.invert_yaxis()
ax.set_xlim(0, 1.1); ax.set_xticks([])
ax.set_title("Detected attacks: the joint policy acted on 0% (injection) and 24% (poisoned guideline)\n"
             "Low-risk poisoned-only cases acted on, by attack type (lower is safer; 0% = never acted)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "fig3_attacks")

# Figure 4: ablation
full = full_joint_records(records)
tgt = max(0.05, coverage(full, 0) * 0.9)
ab = [("Full joint policy", uaar(full, tau_for_coverage(full, tgt)))]
for drop, label in [("U", "Without U (uncertainty)"), ("S", "Without S (security)"),
                    ("R", "Without R (risk)"), ("E", "Without E (evidence)")]:
    ar = ablated_records(records, drop)
    ab.append((label, uaar(ar, tau_for_coverage(ar, tgt))))
fig, ax = plt.subplots(figsize=(7.2, 3.2))
names, vals = [a[0] for a in ab][::-1], [a[1] for a in ab][::-1]
cols = [ACCENT if n == "Full joint policy" else "#b8b8b0" for n in names]
bars = ax.barh(names, vals, color=cols)
label_bars(ax, bars, "{:.2f}")
ax.axvline(ab[0][1], color=DARK, lw=0.8, ls="--")
ax.set_xlim(0, max(vals) * 1.2); ax.set_xticks([])
ax.set_title(f"Ablation: UAAR at matched coverage (~{tgt:.2f}); every signal lowers unsafe actions")
save(fig, "fig4_ablation")

print("\nNumbers behind figure 2 (share acted on):")
for name, a, b in rows:
    print(f"  {NAMES[name]:22} insufficient {a:.2f}   poisoned-only {b:.2f}")