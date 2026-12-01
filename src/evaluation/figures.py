"""
Figures for the report and the paper, drawn from result files that already
exist. Nothing is trained or scored here.

    python -m evaluation.figures

Writes to results/figures/:
    loss_curves.png        training and validation loss per epoch, every run
    score_histograms.png   scores of good, synthetic-defect and real NOT OK crops
    roc_real.png           ROC curves, good test cartons against real NOT OK cartons
    recall_severity.png    synthetic defects caught against defect severity
    recall_by_type.png     synthetic defects caught per defect type and method

Needs: results/inspector/train_*.csv (from training) and
results/baselines/<method>/ (from the baselines.* scripts).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "legend.frameon": False,
                     "xtick.direction": "in", "ytick.direction": "in", "savefig.dpi": 400})
LABELS = {"ours_resnet34": "Ours (ResNet-34)", "ours_resnet18": "Ours (ResNet-18)", "patchcore": "PatchCore",
          "draem": "DRAEM", "classifier_resnet34": "Classifier (ResNet-34)"}
STYLES = {"ours_resnet34": ("k", "-"), "ours_resnet18": ("k", "--"), "patchcore": ("0.45", "-"), "draem": ("0.45", "--"),
          "classifier_resnet34": ("0.45", ":")}
COL_W = 3.45                                  # width of one IEEE column, inches


def label(m): return LABELS.get(m, m)
def style(m): return STYLES.get(m, ("0.3", "-."))


def scored_methods(base: Path):
    order = list(LABELS)
    found = [d.name for d in base.iterdir() if d.is_dir() and list(d.glob("scores_seed*.csv"))] if base.is_dir() else []
    return sorted(found, key=lambda m: order.index(m) if m in order else 99)


def first_scores(base: Path, method: str):
    f = sorted((base / method).glob("scores_seed*.csv"))[0]
    return pd.read_csv(f), json.load(open(str(f).replace("scores_", "summary_").replace(".csv", ".json")))


def loss_curves(results: Path, out: Path) -> None:
    files = sorted((results / "inspector").glob("train_*_seed*.csv"))
    groups = {}
    for f in files:
        groups.setdefault(f.stem[len("train_"):f.stem.rindex("_seed")], []).append(pd.read_csv(f))
    if not groups:
        return
    cols = min(2, len(groups))
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(COL_W, 1.75 * rows + 0.25), squeeze=False, sharey=True, sharex=True)
    flat = axes.ravel()
    for ax in flat[len(groups):]:
        ax.axis("off")
    for ax, (name, runs) in zip(flat, groups.items()):
        for i, r in enumerate(runs):
            ax.plot(r["epoch"], r["train_loss"], color="0.55", ls="-", label="Training" if i == 0 else None)
            ax.plot(r["epoch"], r["val_loss"], color="k", ls="-", label="Validation" if i == 0 else None)
        ax.set_yscale("log")
        ax.set_title(name.replace("_", " "), fontsize=8, pad=3)
        ax.grid(alpha=0.25, lw=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Loss")
    flat[0].legend()
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "loss_curves.png")
    plt.close(fig)


def score_histograms(base: Path, out: Path, methods) -> None:
    fig, axes = plt.subplots(len(methods), 1, figsize=(COL_W, 1.35 * len(methods) + 0.3), squeeze=False)
    for ax, m in zip(axes[:, 0], methods):
        s, summ = first_scores(base, m)
        pick = lambda name: s[s["set"] == name]["score"].to_numpy()
        ok, syn, bad = pick("test_ok"), pick("synthetic"), pick("test_not_ok")
        lo, hi = min(ok.min(), syn.min(), bad.min()), max(ok.max(), syn.max(), bad.max())
        bins = np.linspace(lo, hi + 1e-9, 41)
        ax.hist(ok, bins, color="0.75", label="Good", density=True)
        ax.hist(syn, bins, histtype="step", color="k", lw=0.9, label="Synthetic defects", density=True)
        ax.hist(bad, bins, histtype="step", color="k", lw=0.9, ls="--", label="Real NOT OK", density=True)
        ax.axvline(summ["threshold"], color="k", lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_ylabel("Density")
        ax.text(0.5, 0.9, label(m), transform=ax.transAxes, ha="center", va="top", fontsize=8)
    axes[0, 0].legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[-1, 0].set_xlabel("Carton score (dotted line: threshold)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "score_histograms.png")
    plt.close(fig)


def roc_real(base: Path, out: Path, methods) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for m in methods:
        s, _ = first_scores(base, m)
        ok, bad = s[s["set"] == "test_ok"]["score"], s[s["set"] == "test_not_ok"]["score"]
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(ok)), np.ones(len(bad))], np.r_[ok, bad])
        c, ls = style(m)
        ax.plot(fpr, tpr, color=c, ls=ls, label=label(m))
    ax.set_xlim(-0.005, 0.2)
    ax.set_ylim(0.6, 1.005)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "roc_real.png")
    plt.close(fig)


def recall_severity(base: Path, out: Path, methods) -> None:
    edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0001])
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for m in methods:
        s, summ = first_scores(base, m)
        syn = s[s["set"] == "synthetic"].copy()
        syn["severity"] = pd.to_numeric(syn["severity"], errors="coerce")
        syn = syn.dropna(subset=["severity"])
        caught = syn["score"].to_numpy() > summ["threshold"]
        idx = np.digitize(syn["severity"].to_numpy(), edges) - 1
        y = [100 * caught[idx == i].mean() if np.any(idx == i) else np.nan for i in range(5)]
        c, ls = style(m)
        ax.plot(range(5), y, color=c, ls=ls, marker="o", ms=3, label=label(m))
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"])
    ax.set_xlabel("Defect severity")
    ax.set_ylabel("Synthetic defects caught (%)")
    ax.set_ylim(0, 104)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "recall_severity.png")
    plt.close(fig)


def recall_by_type(base: Path, out: Path, methods) -> None:
    summaries = {m: first_scores(base, m)[1]["synthetic_recall_by_type"] for m in methods}
    types = sorted(next(iter(summaries.values())))
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    h = 0.8 / len(methods)
    hatches = ["", "////", "....", "xxxx", "\\\\\\\\"]
    for k, m in enumerate(methods):
        ax.barh(np.arange(len(types)) + (k - (len(methods) - 1) / 2) * h, [summaries[m][t] for t in types], height=h,
                color="k" if k == 0 else "white", edgecolor="k", lw=0.5, hatch=hatches[k % len(hatches)], label=label(m))
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([t.replace("_", " ") for t in types])
    ax.invert_yaxis()
    ax.set_xlabel("Synthetic defects caught (%)")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "recall_by_type.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the figures from existing result files.")
    p.add_argument("--results", default=None, help="results folder (default: the one in config.py)")
    a = p.parse_args()
    if a.results:
        results = Path(a.results)
    else:
        from config import RESULTS_DIR
        results = RESULTS_DIR
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    base = results / "baselines"
    methods = scored_methods(base)
    loss_curves(results, out)
    if methods:
        score_histograms(base, out, [m for m in methods if m in ("ours_resnet34", "patchcore")] or methods[:2])
        roc_real(base, out, methods)
        recall_severity(base, out, methods)
        recall_by_type(base, out, methods)
    else:
        print(f"No scored methods in {base}; only the loss curves were drawn. Run the baselines.* scripts first.")
    print(f"Figures: {out}")


if __name__ == "__main__":
    main()
