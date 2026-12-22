"""13 scenarios x 4 models table from the fetched Roihu results.

Usage (repo root):  python -X utf8 -I .claude/skills/roihu-station-run/grid_table.py [results_dir]
Reads <results_dir>/<N - scenario name>/100[0-3]-*/*iteration_analysis*.json and
writes <results_dir>/grid_summary.csv.

Binary target (trainDisrupted): F1 is read only against f1_always_positive, PR-AUC as lift
over the base rate.
4-class target (delayClass, JSON has target_type == "multiclass"): AUC and PR-AUC are the
one-vs-rest macro means, F1 is the macro F1 read against f1_macro_majority (always predicting
the most common class), and the 4x4 confusion matrix is also collapsed to "no delay (0-5 min) vs late"
(classes 1-3 = disrupted at 5 min) so a cell can be compared with a trainDisrupted grid run at
TRAIN_DELAY_MINUTES = 5.
"""
import csv
import glob
import json
import os
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "results"
models = {"1000": "xgb", "1001": "lgbm", "1002": "rf", "1003": "logreg"}
order = ("xgb", "lgbm", "rf", "logreg")
TOP_CLASS = "high_over_30_or_cancelled"


def collapsed_binary(cm):
    """(precision, recall, F1, accuracy, positive rate) of 'disrupted' (classes 1-3) vs on time (class 0)."""
    tn = cm[0][0]
    fp = sum(cm[0][1:])
    fn = sum(row[0] for row in cm[1:])
    tp = sum(sum(row[1:]) for row in cm[1:])
    n = tn + fp + fn + tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, (tn + tp) / n, (tp + fn) / n


rows = []
for sdir in glob.glob(os.path.join(root, "*/")):
    m = re.match(r"(\d+) - ", os.path.basename(sdir.rstrip("/\\")))
    if not m:
        continue
    s = int(m.group(1))
    for f in glob.glob(os.path.join(sdir, "100[0-3]-*", "*iteration_analysis*.json")):
        code = os.path.basename(os.path.dirname(f))[:4]
        d = json.load(open(f, encoding="utf-8"))
        t, h = d["final_metrics"], d["holdout_metrics"]
        row = dict(s=s, model=models[code], nf=d["dataset_info"]["features_count"],
                   t_auc=t["test_auc"], t_pr=t["test_pr_auc"],
                   h_auc=h["auc"], h_pr=h["pr_auc"],
                   best=d.get("best_iteration"), n=d["dataset_info"].get("holdout_samples"))
        if d.get("target_type") == "multiclass":
            t_bp, t_br, t_bf1, t_bacc, t_bpos = collapsed_binary(t["confusion_matrix"])
            h_bp, h_br, h_bf1, h_bacc, h_bpos = collapsed_binary(h["confusion_matrix"])
            row.update(
                multiclass=True,
                t_f1=t["test_f1"], t_f1_major=t["f1_macro_majority"], t_bal=t["balanced_accuracy"],
                t_top_f1=t["per_class"][TOP_CLASS]["f1"],
                h_f1=h["f1"], h_f1_major=h["f1_macro_majority"], h_bal=h["balanced_accuracy"],
                h_top_f1=h["per_class"][TOP_CLASS]["f1"],
                h_within1=h.get("within_one_class_accuracy"),
                t_bin_f1=t_bf1, h_bin_prec=h_bp, h_bin_rec=h_br, h_bin_f1=h_bf1, h_bin_acc=h_bacc,
                h_bin_f1base=2 * h_bpos / (1 + h_bpos))
        else:
            row.update(
                multiclass=False,
                t_base=t["positive_rate_test"], h_base=h["positive_rate"],
                h_prec=h["precision"], h_rec=h["recall"], h_f1=h["f1"], h_f1base=h["f1_always_positive"])
        rows.append(row)
if not rows:
    sys.exit(f"no results found under {root}")
kinds = {r["multiclass"] for r in rows}
if len(kinds) > 1:
    sys.exit("results mix binary and multiclass cells; fetch one grid at a time")
multiclass = kinds.pop()
rows.sort(key=lambda r: (r["s"], r["model"]))
scenarios = sorted({r["s"] for r in rows})
print(len(rows), "cells (expected 52)", "- 4-class target" if multiclass else "- binary target")


def cells(s, fmt):
    rs = {r["model"]: r for r in rows if r["s"] == s}
    return "  ".join(fmt(rs[m]) if m in rs else "   -   " for m in order)


if multiclass:
    print("\nHOLD-OUT macro ROC-AUC, one-vs-rest (test in brackets)")
    print("scen nfeat |  xgb          lgbm         rf           logreg")
    for s in scenarios:
        nf = next(r for r in rows if r["s"] == s)["nf"]
        print(f"{s:>4} {nf:>5} | " + cells(s, lambda r: f"{r['h_auc']:.3f} ({r['t_auc']:.3f})"))

    print("\nHOLD-OUT macro F1 (majority-class reference in the last column; test in brackets)")
    print("scen |  xgb          lgbm         rf           logreg       | majority")
    for s in scenarios:
        major = next(r for r in rows if r["s"] == s)["h_f1_major"]
        print(f"{s:>4} | " + cells(s, lambda r: f"{r['h_f1']:.3f} ({r['t_f1']:.3f})") + f" | {major:.3f}")

    print("\nHOLD-OUT balanced accuracy / F1 of the top class (>15 min or cancelled)")
    print("scen |  xgb          lgbm         rf           logreg")
    for s in scenarios:
        print(f"{s:>4} | " + cells(s, lambda r: f"{r['h_bal']:.3f}/{r['h_top_f1']:.3f}"))

    print("\nHOLD-OUT collapsed to on time vs late: F1 against the always-late F1")
    for s in scenarios:
        b = max((r for r in rows if r["s"] == s), key=lambda r: r["h_auc"])
        print(f"{s:>4} best={b['model']:<6} macro-AUC {b['h_auc']:.3f}  P {b['h_bin_prec']:.3f} "
              f"R {b['h_bin_rec']:.3f}  F1 {b['h_bin_f1']:.3f} vs always {b['h_bin_f1base']:.3f} "
              f"({b['h_bin_f1'] - b['h_bin_f1base']:+.3f})")
else:
    print("\nHOLD-OUT ROC-AUC (test ROC-AUC in brackets)")
    print("scen nfeat |  xgb          lgbm         rf           logreg")
    for s in scenarios:
        nf = next(r for r in rows if r["s"] == s)["nf"]
        print(f"{s:>4} {nf:>5} | " + cells(s, lambda r: f"{r['h_auc']:.3f} ({r['t_auc']:.3f})"))

    print("\nHOLD-OUT PR-AUC lift over base rate (PR-AUC - base)")
    print("scen | " + "  ".join(f"{m:>7}" for m in order) + "   base")
    for s in scenarios:
        base = next(r for r in rows if r["s"] == s)["h_base"]
        print(f"{s:>4} | " + cells(s, lambda r: f"{r['h_pr'] - r['h_base']:+.3f}  ") + f"  {base:.3f}")

    print("\nHOLD-OUT best-AUC model per scenario; F1 against the always-disrupted F1")
    for s in scenarios:
        b = max((r for r in rows if r["s"] == s), key=lambda r: r["h_auc"])
        print(f"{s:>4} best={b['model']:<6} AUC {b['h_auc']:.3f}  P {b['h_prec']:.3f} R {b['h_rec']:.3f}  "
              f"F1 {b['h_f1']:.3f} vs always {b['h_f1base']:.3f} ({b['h_f1'] - b['h_f1base']:+.3f})")

fieldnames = list(rows[0].keys())
out = os.path.join(root, "grid_summary.csv")
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
print("\nwrote", out)
