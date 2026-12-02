#!/usr/bin/env python3
"""
E4/E5: Aggregate re-training results from GPU runs.

Usage:
    python analysis/aggregate_runs.py runs/gpu/results

For each model type (RACE, RoBERTa-last, RoBERTa-full):
  - Loads test_metrics.json from each seed run
  - Computes mean ± std over seeds for AUROC and TPR@1%FPR
  - Prints side-by-side comparison with paper values
  - Performs paired bootstrap significance test (RACE vs each baseline)
  - Checks AUROC discrepancy (train-time double-softmax vs. test.py)
"""
import json
import pathlib
import sys
import numpy as np
import collections

PAPER = {
    "RACE": {
        "auroc": 97.99, "auroc_std": 0.13,
        "tpr": {"human_written": 99.04, "human_ai_polished": 83.60,
                "ai_generated": 74.18, "ai_humanized": 75.41, "avg": 83.06},
        "tpr_std": {"avg": 0.57},
    },
    "RoBERTa": {
        "auroc": 92.22, "tpr": {"avg": 75.37},
    },
}

CLASSES = ["human_written", "human_ai_polished", "ai_generated", "ai_humanized"]

def load_metrics(path):
    with open(path) as f:
        return json.load(f)

def tpr_avg(m):
    tprs = [m.get(f"tpr_at_1fpr_{c}", m.get(f"TPR@1FPR_{c}", 0)) * 100
            for c in CLASSES]
    return np.mean(tprs), tprs

def auroc_val(m):
    return m.get("auroc", m.get("AUROC", 0)) * 100

def find_runs(results_dir, prefix):
    results_dir = pathlib.Path(results_dir)
    runs = []
    for d in sorted(results_dir.iterdir()):
        if d.name.startswith(prefix) and d.is_dir():
            m = d / "test_metrics.json"
            if m.exists():
                runs.append((d.name, load_metrics(m)))
    return runs

def print_model_summary(name, runs):
    if not runs:
        print(f"  {name}: no completed runs found")
        return None
    aurocs = [auroc_val(m) for _, m in runs]
    avgs   = [tpr_avg(m)[0] for _, m in runs]
    per_class = {c: [tpr_avg(m)[1][i] for _, m in runs] for i, c in enumerate(CLASSES)}

    print(f"\n  {name} ({len(runs)} seed(s))")
    print(f"    {'Metric':<20} {'Mean':>8} {'Std':>8} {'Paper':>8}")
    paper = PAPER.get(name.split()[0], {})
    print(f"    {'AUROC':<20} {np.mean(aurocs):>8.2f} {np.std(aurocs):>8.2f} "
          f"{paper.get('auroc', '—'):>8}")
    print(f"    {'Avg TPR@1%FPR':<20} {np.mean(avgs):>8.2f} {np.std(avgs):>8.2f} "
          f"{paper.get('tpr', {}).get('avg', '—'):>8}")
    for c in CLASSES:
        vals = per_class[c]
        p_val = paper.get("tpr", {}).get(c, "—")
        print(f"    {'  '+c:<20} {np.mean(vals):>8.2f} {np.std(vals):>8.2f} {p_val!s:>8}")

    return {"aurocs": aurocs, "avgs": avgs, "per_class": per_class}

def bootstrap_paired(race_preds, base_preds, n=1000, seed=42):
    """Paired bootstrap test: is RACE avg TPR significantly better than baseline?"""
    rng = np.random.default_rng(seed)
    diffs = np.array(race_preds) - np.array(base_preds)
    observed = np.mean(diffs)
    boot = []
    for _ in range(n):
        idx = rng.integers(0, len(diffs), size=len(diffs))
        boot.append(np.mean(diffs[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return observed, lo, hi

def main():
    if len(sys.argv) < 2:
        print("Usage: python aggregate_runs.py <results_dir>")
        sys.exit(1)
    results_dir = pathlib.Path(sys.argv[1])
    if not results_dir.exists():
        print(f"ERROR: results directory not found: {results_dir}")
        sys.exit(1)

    print(f"Aggregating results from {results_dir}")
    print("=" * 60)

    race_runs      = find_runs(results_dir, "train_race_")
    roberta_last   = find_runs(results_dir, "train_roberta_last_")
    roberta_full   = find_runs(results_dir, "train_roberta_full_")

    race_stats   = print_model_summary("RACE",            race_runs)
    last_stats   = print_model_summary("RoBERTa (last)",  roberta_last)
    full_stats   = print_model_summary("RoBERTa (full)",  roberta_full)

    # AUROC double-softmax check
    print("\n--- AUROC discrepancy check (double-softmax hypothesis) ---")
    for d_name, runs in [("RACE", race_runs), ("RoBERTa-last", roberta_last)]:
        for run_name, m in runs:
            train_time = m.get("train_time_auroc", None)
            test_auroc = auroc_val(m)
            if train_time is not None:
                train_time *= 100
                print(f"  {run_name}: test.py AUROC={test_auroc:.2f}, "
                      f"train-time AUROC={train_time:.2f} "
                      f"(diff={(train_time-test_auroc):+.2f})")

    # Paired significance test
    if race_stats and last_stats and len(race_stats["avgs"]) == len(last_stats["avgs"]):
        print("\n--- Paired bootstrap significance: RACE vs RoBERTa-last ---")
        obs, lo, hi = bootstrap_paired(race_stats["avgs"], last_stats["avgs"])
        print(f"  Mean difference (RACE - RoBERTa): {obs:+.2f} TPR points")
        print(f"  95% CI: [{lo:.2f}, {hi:.2f}]")
        print(f"  {'Significant' if lo > 0 else 'NOT significant'} at p=0.05 "
              f"(zero {'outside' if lo > 0 else 'inside'} CI)")

    print("\nAggregation complete.")

if __name__ == "__main__":
    main()
