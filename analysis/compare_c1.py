#!/usr/bin/env python3
"""
E2: Compare our evaluation of the released checkpoint against the authors' log.

Loads:
  - runs/C1_official_eval/test_predictions.json  (our predictions)
  - data/drive/ckpt_*/test_metrics.json           (authors' log)
  - data/drive/ckpt_*/test_predictions.json       (authors' predictions)

Reports:
  - Per-class and average AUROC and TPR@1%FPR
  - 100% label agreement check (or mismatches)
  - Bootstrap 95% CI for avg TPR@1%FPR
  - Double-softmax simulation (AUROC discrepancy check)
"""
import json
import pathlib
import numpy as np
from sklearn.metrics import roc_auc_score
import argparse

ROOT = pathlib.Path(__file__).parent.parent
RUNS = ROOT / "runs"
DATA = ROOT / "data/drive"

CLASSES = ["human_written", "human_ai_polished", "ai_generated", "ai_humanized"]
CLASS_NAMES = ["Human", "Polished", "Generated", "Humanized"]

def load_json(path):
    with open(path) as f:
        return json.load(f)

def tpr_at_fpr(y_true, scores, fpr_threshold=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, fpr_threshold, side="right") - 1
    idx = max(0, min(idx, len(tpr)-1))
    return float(tpr[idx])

def extract_label(p):
    """Extract ground-truth class from prediction dict.
    Tries 'label' key first, then parses it from the item id string.
    id format: <domain>-<hash>_<label_slug>_<model>
    e.g. news-abc123_human_ai_polished_gpt-3.5-turbo  → human_ai_polished
         news-abc123_human_written                     → human_written
    """
    if "label" in p:
        return p["label"]
    item_id = p.get("id", "")
    # Strip domain prefix (everything up to and including first '-<hash>_')
    # then match one of the known class slugs
    for cls in sorted(CLASSES, key=len, reverse=True):  # longest first
        if f"_{cls}_" in item_id or item_id.endswith(f"_{cls}"):
            return cls
    # Fallback: try splitting on '_' and matching substrings
    parts = item_id.split("_")
    for cls in CLASSES:
        cls_parts = cls.split("_")
        for i in range(len(parts) - len(cls_parts) + 1):
            if parts[i:i+len(cls_parts)] == cls_parts:
                return cls
    raise ValueError(f"Cannot extract label from id: {item_id!r}")

def compute_metrics(predictions, double_softmax=False):
    labels = [extract_label(p) for p in predictions]
    aurocs, tprs = [], []
    for i, cls in enumerate(CLASSES):
        y_true = np.array([1 if l == cls else 0 for l in labels])
        logits = np.array([p["logits"][i] for p in predictions])
        if double_softmax:
            # Simulate the training-script bug: softmax applied twice
            from scipy.special import softmax as sp_softmax
            probs = sp_softmax(logits.reshape(1, -1))[0]  # already softmax'd
            scores = sp_softmax(probs.reshape(1, -1))[0]
        else:
            scores = logits
        aurocs.append(roc_auc_score(y_true, scores) * 100)
        tprs.append(tpr_at_fpr(y_true, scores) * 100)
    return aurocs, tprs

def bootstrap_ci(predictions, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_docs = len(predictions)
    avgs = []
    for _ in range(n):
        idx = rng.integers(0, n_docs, size=n_docs)
        sample = [predictions[i] for i in idx]
        _, tprs = compute_metrics(sample)
        avgs.append(np.mean(tprs))
    lo, hi = np.percentile(avgs, [2.5, 97.5])
    return lo, hi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--our_preds", default=None,
                        help="Path to our test_predictions.json")
    parser.add_argument("--authors_preds", default=None,
                        help="Path to authors' test_predictions.json")
    parser.add_argument("--authors_metrics", default=None,
                        help="Path to authors' test_metrics.json")
    args = parser.parse_args()

    # Auto-locate files
    our_pred_path = args.our_preds or RUNS / "C1_official_eval/test_predictions.json"
    ckpt_dirs = list((DATA).glob("ckpt_*"))
    authors_pred_path = args.authors_preds or (ckpt_dirs[0] / "test_predictions.json" if ckpt_dirs else None)
    authors_metrics_path = args.authors_metrics or (ckpt_dirs[0] / "test_metrics.json" if ckpt_dirs else None)

    if not pathlib.Path(our_pred_path).exists():
        print(f"ERROR: Our predictions not found at {our_pred_path}")
        print("Run Step 5 (evaluate released checkpoint) first.")
        return

    our_preds = load_json(our_pred_path)
    aurocs, tprs = compute_metrics(our_preds)

    print("=" * 65)
    print(f"{'Source':<35} {'AUROC':>6}  {'Human':>6} {'Polish':>6} {'Genrtd':>6} {'Human':>6}  {'Avg':>6}")
    print("-" * 65)
    print(f"{'Ours (M4, test.py)':<35} {np.mean(aurocs):>6.2f}  "
          + "  ".join(f"{t:>6.2f}" for t in tprs)
          + f"  {np.mean(tprs):>6.2f}")

    # Authors' log
    if authors_metrics_path and pathlib.Path(authors_metrics_path).exists():
        am = load_json(authors_metrics_path)
        # keys: tpr_at_1_fpr_class_0..3, tpr_at_1_fpr_macro, auroc_macro
        auth_tprs = [am.get(f'tpr_at_1_fpr_class_{i}', 0)*100 for i in range(4)]
        auth_auroc = am.get('auroc_macro', 0)*100
        auth_avg   = am.get('tpr_at_1_fpr_macro', 0)*100
        print(f"{'Authors released checkpoint':<35} {auth_auroc:>6.2f}  "
              + "  ".join(f"{t:>6.2f}" for t in auth_tprs)
              + f"  {auth_avg:>6.2f}")

    # Double-softmax simulation
    aurocs_ds, tprs_ds = compute_metrics(our_preds, double_softmax=True)
    print(f"{'Ours, simulated double softmax':<35} {np.mean(aurocs_ds):>6.2f}  "
          + "  ".join(f"{t:>6.2f}" for t in tprs_ds)
          + f"  {np.mean(tprs_ds):>6.2f}")
    print("=" * 65)

    # Label agreement
    if authors_pred_path and pathlib.Path(authors_pred_path).exists():
        auth_preds = load_json(authors_pred_path)
        our_labels  = [p.get("prediction", p.get("predicted_label")) for p in our_preds]
        auth_labels = [p.get("prediction", p.get("predicted_label")) for p in auth_preds]
        matches = sum(a == b for a, b in zip(our_labels, auth_labels))
        pct = matches / len(our_labels) * 100
        print(f"\nLabel agreement: {matches}/{len(our_labels)} ({pct:.1f}%) match authors' predictions")

    # Bootstrap CI
    print("\nComputing bootstrap 95% CI for avg TPR@1%FPR (1000 resamples)...")
    lo, hi = bootstrap_ci(our_preds)
    print(f"  95% CI: [{lo:.2f}, {hi:.2f}]  (paper reports [{80.48:.2f}, {87.42:.2f}])")

if __name__ == "__main__":
    main()
