"""
What every method in the comparison shares: the test data, the threshold
rule, the measures and the output files.

A method is anything that can turn a list of label crops into one score per
crop (higher = more likely defective) and, if it can, a defect map per crop.
All methods are given exactly the same images:

    threshold set   300 good validation crops, exactly as captured
    good test       every good test crop (held-out capture minutes)
    real NOT OK     every real NOT OK crop
    synthetic       the synthetic test set from `python -m generator.make export`
    shortcut checks 200 good test crops, retouched and redrawn

Threshold rule for the comparison: the highest score of any image in the
threshold set, with no margin. Methods score on different scales, so the
fixed margin of 0.05 that the main evaluation adds would not mean the same
thing for each of them. The main evaluation also adds shifted, brightened
and retouched copies to its threshold set; those are left out here because
only our own training shows the model such copies. The figures for our model
therefore differ slightly from those of evaluation.evaluate. Two measures that need no threshold are reported as
well: AUROC, and the share of defects caught when 0.5 % of good test cartons
are rejected.

Outputs, in results/baselines/<method>/:
    scores_seed<n>.csv      one row per test image
    summary_seed<n>.json    the measures
"""
from __future__ import annotations

import csv
import json
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import DEVICE, RESULTS_DIR, SYNTHETIC
from evaluation.evaluate import CROPS_LOG, SHORTCUT_CHECK_CROPS, frame_of, load_synthetic_test, minute_of, share
from generator.setup import new_generator
from inspector.dataset import THRESHOLD_CROPS, load_crops

BASELINE_RESULTS_DIR = RESULTS_DIR / "baselines"
FIXED_FALSE_REJECT = 0.005
Scorer = Callable[[List[np.ndarray]], Tuple[np.ndarray, Optional[List[np.ndarray]]]]


def load_eval_data() -> dict:
    ok_imgs, ok_names = load_crops("test_ok")
    bad_imgs, bad_names = load_crops("test_not_ok")
    syn_rows, syn_imgs, syn_masks = load_synthetic_test()
    gen = new_generator(777) if SYNTHETIC else None            # same seed as evaluation.evaluate
    sub = np.linspace(0, len(ok_imgs) - 1, min(SHORTCUT_CHECK_CROPS, len(ok_imgs))).astype(int)
    kinds = {}
    if CROPS_LOG.exists():
        kinds = {r["crop"]: r["annotated_status"] for r in csv.DictReader(open(CROPS_LOG))}
    data = {
        "bad_kinds": [kinds.get(n, "unlabelled") for n in bad_names],
        "val_good": load_crops("val_ok", limit=THRESHOLD_CROPS, seed=54321)[0],
        "ok_imgs": ok_imgs, "ok_names": ok_names, "bad_imgs": bad_imgs, "bad_names": bad_names,
        "syn_rows": syn_rows, "syn_imgs": syn_imgs, "syn_masks": syn_masks,
        "retouched": [gen.retouch_clean(ok_imgs[i]) for i in sub] if gen else [],
        "redrawn": [gen.redraw_clean(ok_imgs[i]) for i in sub] if gen else [],
    }
    if not SYNTHETIC:
        sub = []
    print(f"Comparison data: {len(data['val_good'])} good validation crops for the threshold | {len(ok_imgs)} good test | "
          f"{len(bad_imgs)} real NOT OK | {len(syn_imgs)} synthetic defects | {len(sub)} retouched and {len(sub)} redrawn")
    return data


def time_scorer(scorer: Scorer, image: np.ndarray, runs: int = 40, warmup: int = 8) -> float:
    """Median time to score one crop, in ms, on the device the method runs on."""
    times = []
    for i in range(warmup + runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        scorer([image])
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def evaluate_scorer(method: str, seed: int, scorer: Scorer, data: dict, note: str = "", parameters_m: float = 0.0) -> dict:
    out_dir = BASELINE_RESULTS_DIR / method
    out_dir.mkdir(parents=True, exist_ok=True)

    val, _ = scorer(data["val_good"])
    ok, _ = scorer(data["ok_imgs"])
    bad, _ = scorer(data["bad_imgs"])
    syn, syn_maps = scorer(data["syn_imgs"])
    ret, _ = scorer(data["retouched"])
    red, _ = scorer(data["redrawn"])

    threshold = float(np.max(val))                                    # a carton is rejected when its score is ABOVE this
    fixed = float(np.quantile(ok, 1.0 - FIXED_FALSE_REJECT))
    pixel_auroc = float("nan")
    if syn_maps is not None and len(syn_maps):
        px_true, px_score = [], []
        for mask, m in zip(data["syn_masks"], syn_maps):              # a sample of pixels keeps this fast
            px_true.append((mask[::4, ::4] > 0).ravel())
            px_score.append(np.asarray(m, dtype=np.float32)[::4, ::4].ravel())
        pixel_auroc = float(roc_auc_score(np.concatenate(px_true), np.concatenate(px_score)))

    by_type = {}
    for t in sorted({r["types"] for r in data["syn_rows"] if "|" not in r["types"]}):
        sel = np.array([r["types"] == t for r in data["syn_rows"]])
        by_type[t] = round(100.0 * float(np.mean(syn[sel] > threshold)), 2)

    by_kind = {}
    for kind in sorted(set(data["bad_kinds"])):
        sel = np.array([k == kind for k in data["bad_kinds"]])
        by_kind[kind] = f"{int(np.sum(bad[sel] > threshold))}/{int(sel.sum())}"

    summary = {
        "method": method, "seed": seed, "note": note, "parameters_m": round(parameters_m, 1),
        "threshold": threshold,
        "false_reject_pct": round(100.0 * float(np.mean(ok > threshold)), 3),
        "real_caught": int(np.sum(bad > threshold)), "real_total": int(len(bad)),
        "real_recall_pct": round(100.0 * float(np.mean(bad > threshold)), 2),
        "real_auroc": round(float(roc_auc_score(np.r_[np.zeros(len(ok)), np.ones(len(bad))], np.r_[ok, bad])), 5),
        "real_recall_at_fixed_fr_pct": round(100.0 * float(np.mean(bad > fixed)), 2),
        "synthetic_recall_pct": round(100.0 * share(syn > threshold), 2),
        "synthetic_auroc": round(float(roc_auc_score(np.r_[np.zeros(len(ok)), np.ones(len(syn))], np.r_[ok, syn]))
                                 if len(syn) else float("nan"), 5),
        "synthetic_recall_at_fixed_fr_pct": round(100.0 * share(syn > fixed), 2),
        "pixel_auroc": round(pixel_auroc, 5),
        "retouched_reject_pct": round(100.0 * share(ret > threshold), 2),
        "redrawn_reject_pct": round(100.0 * share(red > threshold), 2),
        "ms_per_carton": round(time_scorer(scorer, data["ok_imgs"][0]), 2), "device": DEVICE,
        "synthetic_recall_by_type": by_type,
        "real_caught_by_kind": by_kind,
    }

    with open(out_dir / f"scores_seed{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "image", "kind", "severity", "minute", "score", "rejected"])
        for n, s in zip(data["ok_names"], ok):
            w.writerow(["test_ok", frame_of(n), "good", "", minute_of(n), f"{s:.6f}", int(s > threshold)])
        for n, s in zip(data["bad_names"], bad):
            w.writerow(["test_not_ok", frame_of(n), "real", "", minute_of(n), f"{s:.6f}", int(s > threshold)])
        for r, s in zip(data["syn_rows"], syn):
            w.writerow(["synthetic", r["image"], r["types"], r["severity"], "", f"{s:.6f}", int(s > threshold)])
        for s in val:
            w.writerow(["val_good", "", "good", "", "", f"{s:.6f}", ""])
        for kind, arr in (("retouched", ret), ("redrawn", red)):
            for s in arr:
                w.writerow(["shortcut", "", kind, "", "", f"{s:.6f}", int(s > threshold)])
    with open(out_dir / f"summary_seed{seed}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n--- {method} seed {seed} ---")
    print(f"Threshold {threshold:.4f} (highest of {len(val)} good validation crops)")
    print(f"Good test cartons rejected : {int(np.sum(ok > threshold))}/{len(ok)} = {summary['false_reject_pct']:.2f}%")
    print(f"Real NOT OK caught         : {summary['real_caught']}/{summary['real_total']} | AUROC {summary['real_auroc']:.4f} | "
          f"at {100 * FIXED_FALSE_REJECT:.1f}% false rejects: {summary['real_recall_at_fixed_fr_pct']:.1f}%")
    if len(by_kind) > 1:
        print("      " + "  ".join(f"{k} {v}" for k, v in by_kind.items()))
    if len(syn):
        print(f"Synthetic defects caught   : {summary['synthetic_recall_pct']:.2f}% | AUROC {summary['synthetic_auroc']:.4f} | "
              f"at {100 * FIXED_FALSE_REJECT:.1f}% false rejects: {summary['synthetic_recall_at_fixed_fr_pct']:.1f}%"
              + ("" if syn_maps is None else f" | pixel AUROC {pixel_auroc:.4f}"))
        print("      " + "  ".join(f"{t} {v:.0f}%" for t, v in by_type.items()))
        print(f"Shortcut checks            : retouched rejected {summary['retouched_reject_pct']:.1f}% | redrawn rejected {summary['redrawn_reject_pct']:.1f}%")
    print(f"Time per carton ({DEVICE})  : {summary['ms_per_carton']:.1f} ms")
    return summary
