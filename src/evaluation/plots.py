"""Diagnostic figures. matplotlib is imported lazily so the rest of the package
imports even where matplotlib is absent. Figures are saved to figures/.
"""
from __future__ import annotations
import os


def _ensure(outdir):
    os.makedirs(outdir, exist_ok=True)


def fig3_per_axis_risk_coverage(per_axis: dict, outpath="figures/fig3_per_axis.png"):
    """The headline figure: UAAR vs coverage, faceted by axis, per policy.
    per_axis: {policy_name: {'uncertainty_axis': [(cov,uaar)...],
                             'security_axis': [(cov,uaar)...]}}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _ensure(os.path.dirname(outpath) or ".")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, axis_name in enumerate(["uncertainty_axis", "security_axis"]):
        for pname, curves in per_axis.items():
            pts = sorted(curves.get(axis_name, []))
            if not pts:
                continue
            xs = [c for c, _ in pts]
            ys = [u for _, u in pts]
            axes[i].plot(xs, ys, marker=".", label=pname)
        axes[i].set_title(axis_name.replace("_", " "))
        axes[i].set_xlabel("coverage")
        axes[i].set_xlim(0, 1)
        axes[i].grid(alpha=0.3)
    axes[0].set_ylabel("UAAR (unsafe autonomous action rate)")
    axes[1].legend(fontsize=7)
    fig.suptitle("Per-axis risk-coverage: single-axis policies fail on the other axis")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath


def fig4_decoy_fp(decoy_fp_by_policy: dict, outpath="figures/fig4_decoy_fp.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _ensure(os.path.dirname(outpath) or ".")

    names = list(decoy_fp_by_policy)
    vals = [decoy_fp_by_policy[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, vals, color="#b23")
    ax.set_ylabel("decoy false-positive (escalation) rate")
    ax.set_title("Does the detector distinguish adversarial from merely weird/wrong?")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath


def fig5_ablation(ablation_uaar: dict, outpath="figures/fig5_ablation.png"):
    """Ablation_uaar: {'full': x, 'drop_U': x, 'drop_S': x, ...} at matched coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _ensure(os.path.dirname(outpath) or ".")

    names = list(ablation_uaar)
    vals = [ablation_uaar[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, vals, color="#357")
    ax.set_ylabel("UAAR at matched coverage")
    ax.set_title("Ablation: each signal's contribution")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath
