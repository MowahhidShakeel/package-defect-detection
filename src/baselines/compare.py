"""
Puts every method that has been scored into one table and two figures.

    python -m baselines.compare

Reads results/baselines/<method>/summary_seed*.json and scores_seed*.csv and writes, in results/baselines/:
    comparison.csv      one row per method, mean over its seeds (and the spread where there are several)
    roc_real.png        ROC curves, good test cartons against real NOT OK cartons
    scores.png          score distributions per method, with the threshold
"""
from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from baselines.common import BASELINE_RESULTS_DIR

COLUMNS = [("false_reject_pct", "Good rejected %"), ("real_recall_pct", "Real caught %"), ("real_auroc", "Real AUROC"),
           ("real_recall_at_fixed_fr_pct", "Real caught % @0.5% FR"), ("synthetic_recall_pct", "Synthetic caught %"),
           ("synthetic_auroc", "Synthetic AUROC"), ("pixel_auroc", "Pixel AUROC"), ("retouched_reject_pct", "Retouched rejected %"),
           ("redrawn_reject_pct", "Redrawn rejected %"), ("ms_per_carton", "ms / carton"), ("parameters_m", "Params (M)")]


def read_scores(path):
    rows = list(csv.DictReader(open(path)))
    pick = lambda s: np.array([float(r["score"]) for r in rows if r["set"] == s])
    return pick("test_ok"), pick("test_not_ok"), pick("synthetic")


def main() -> None:
    methods = sorted(d for d in BASELINE_RESULTS_DIR.iterdir() if d.is_dir() and list(d.glob("summary_seed*.json")))
    if not methods:
        raise SystemExit(f"Nothing in {BASELINE_RESULTS_DIR} yet. Run the baselines first (see the README).")
    table = []
    for d in methods:
        runs = [json.load(open(f)) for f in sorted(d.glob("summary_seed*.json"))]
        row = {"method": d.name, "seeds": len(runs)}
        for key, _ in COLUMNS:
            vals = np.array([r[key] for r in runs], dtype=float)
            row[key] = round(float(np.nanmean(vals)), 3) if not np.all(np.isnan(vals)) else ""
            if len(runs) > 1 and key not in ("parameters_m",):
                row[key + "_std"] = round(float(np.nanstd(vals)), 3) if not np.all(np.isnan(vals)) else ""
        row["note"] = runs[0].get("note", "")
        table.append(row)
    keys = ["method", "seeds"] + [k for k, _ in COLUMNS] + sorted({k for r in table for k in r if k.endswith("_std")}) + ["note"]
    with open(BASELINE_RESULTS_DIR / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)

    print(f"{'Method':<26}{'Seeds':>6}" + "".join(f"{label:>24}" for _, label in COLUMNS))
    for r in table:
        print(f"{r['method']:<26}{r['seeds']:>6}" + "".join(f"{str(r[k]) if r[k] != '' else '-':>24}" for k, _ in COLUMNS))
    print("\nThreshold for every method: the highest score among the good validation images, no margin.")
    print("'@0.5% FR' = share caught when the threshold is set so that 0.5% of good test cartons are rejected.")
    print("The synthetic test set comes from our own generator, so it favours methods trained on it (ours, classifier).")

    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=200)
    for d in methods:
        ok, bad, _ = read_scores(sorted(d.glob("scores_seed*.csv"))[0])
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(ok)), np.ones(len(bad))], np.r_[ok, bad])
        ax.plot(fpr, tpr, label=d.name, lw=1.4)
    ax.set_xlabel("Good cartons rejected (false positive rate)")
    ax.set_ylabel("Real NOT OK caught (true positive rate)")
    ax.set_xlim(-0.01, 0.3)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(BASELINE_RESULTS_DIR / "roc_real.png")
    plt.close(fig)

    fig, axes = plt.subplots(len(methods), 1, figsize=(6, 1.9 * len(methods)), dpi=200, squeeze=False)
    for ax, d in zip(axes[:, 0], methods):
        ok, bad, syn = read_scores(sorted(d.glob("scores_seed*.csv"))[0])
        thr = json.load(open(sorted(d.glob("summary_seed*.json"))[0]))["threshold"]
        present = [a for a in (ok, bad, syn) if len(a)]                # no synthetic scores with --no-synthetic
        lo, hi = float(min(a.min() for a in present)), float(max(a.max() for a in present))
        bins = np.linspace(lo, hi + 1e-9, 50)
        ax.hist(ok, bins, alpha=0.6, label="good", density=True)
        if len(syn):
            ax.hist(syn, bins, alpha=0.6, label="synthetic defects", density=True)
        ax.hist(bad, bins, alpha=0.6, label="real NOT OK", density=True)
        ax.axvline(thr, color="k", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_title(d.name, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=6, ncol=3)
    axes[-1, 0].set_xlabel("score (dashed line = threshold)", fontsize=8)
    fig.tight_layout()
    fig.savefig(BASELINE_RESULTS_DIR / "scores.png")
    plt.close(fig)
    print(f"\nTable and figures: {BASELINE_RESULTS_DIR}")


if __name__ == "__main__":
    main()
