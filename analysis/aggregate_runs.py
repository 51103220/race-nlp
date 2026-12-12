"""E4/E5: tổng hợp kết quả các run train lại (RACE, RoBERTa) và so với paper.

Đọc mọi run trong <results_dir>/<run_name>/<timestamp>/ (cấu trúc do train.py tạo ra):
  - test_predictions.json : logits do test.py tính lại  -> metric "đúng" (từ logits)
  - train_time_test_metrics.json : metric do train.py tính (bị softmax 2 lần), nếu có
Nhóm các run theo tên config bỏ hậu tố seed (_s3407, _s42, ...), in mean ± std, rồi
paired bootstrap so sánh RACE với từng baseline trên cùng tập test.

Dùng:  python analysis/aggregate_runs.py runs
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_c1 import LABEL2ID, metrics, softmax, tpr_at_fpr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUP_NAMES = {"train_race": "RACE (E4)", "train_roberta_last": "RoBERTa, last layer (E5a)",
               "train_roberta_full": "RoBERTa, full fine-tuning (E5b)"}
PAPER = {"train_race": (97.99, 83.06), "train_roberta_full": (92.22, 75.37)}  # (AUROC, avg TPR@1%FPR)


def load_labels(test_file):
    return {json.loads(l)["item_id"]: LABEL2ID[json.loads(l)["label"]] for l in open(test_file)}


def load_run(run_dir, labels):
    preds = json.load(open(run_dir / "test_predictions.json"))
    ids = [p["id"] for p in preds]
    probs = softmax(np.array([p["logits"] for p in preds]))
    y = np.array([labels[i] for i in ids])
    auroc, tprs, avg = metrics(probs, y)
    tt = run_dir / "train_time_test_metrics.json"
    tt_auroc = json.load(open(tt)).get("auroc_macro") if tt.exists() else None
    return dict(ids=ids, probs=probs, y=y, auroc=auroc, tprs=tprs, avg=avg, tt_auroc=tt_auroc)


def paired_bootstrap(a, b, n=1000, seed=0):
    """Khoảng tin cậy 95% của hiệu avg TPR@1%FPR (a - b) trên cùng các mẫu test."""
    order = {i: k for k, i in enumerate(b["ids"])}
    idx_b = np.array([order[i] for i in a["ids"]])
    pb, y = b["probs"][idx_b], a["y"]
    rng = np.random.default_rng(seed)

    def avg_tpr(probs, labels):
        return np.mean([tpr_at_fpr((labels == c).astype(int), probs[:, c]) for c in range(4)])

    diffs = []
    for _ in range(n):
        s = rng.integers(0, len(y), len(y))
        if len(np.unique(y[s])) < 4:  # một lớp biến mất khỏi mẫu lặp: bỏ qua
            continue
        diffs.append(avg_tpr(a["probs"][s], y[s]) - avg_tpr(pb[s], y[s]))
    return np.percentile(diffs, [2.5, 97.5]) * 100


def fmt(xs):
    xs = np.array(xs) * 100
    return f"{xs.mean():.2f}±{xs.std(ddof=0):.2f}" if len(xs) > 1 else f"{xs[0]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--test_file", default=str(ROOT / "data/drive/hart_split/test_graph.jsonl"))
    args = ap.parse_args()

    labels = load_labels(args.test_file)
    groups = {}
    for run_dir in sorted(Path(args.results_dir).glob("*/*/")):
        if not (run_dir / "test_predictions.json").exists():
            continue
        key = re.sub(r"_s\d+$", "", run_dir.parent.name)
        if key in GROUP_NAMES:
            groups.setdefault(key, []).append(load_run(run_dir, labels))

    print(f"{'Model':34s} {'n':>2s} {'AUROC':>12s} {'AUROC(train.py)':>16s} "
          f"{'Human':>12s} {'Polished':>12s} {'Generated':>12s} {'Humanized':>12s} {'Avg TPR':>12s}  paper")
    for key, runs in groups.items():
        tt = [r["tt_auroc"] for r in runs if r["tt_auroc"] is not None]
        paper = PAPER.get(key)
        print(f"{GROUP_NAMES[key]:34s} {len(runs):2d} {fmt([r['auroc'] for r in runs]):>12s} "
              f"{(fmt(tt) if tt else '-'):>16s} "
              + " ".join(f"{fmt([r['tprs'][c] for r in runs]):>12s}" for c in range(4))
              + f" {fmt([r['avg'] for r in runs]):>12s}  "
              + (f"{paper[0]:.2f} / {paper[1]:.2f}" if paper else "-"))

    if "train_race" in groups:
        race = groups["train_race"][0]
        for key, runs in groups.items():
            if key != "train_race":
                lo, hi = paired_bootstrap(race, runs[0])
                print(f"Paired bootstrap, avg TPR@1%FPR of RACE - {GROUP_NAMES[key]} "
                      f"(first seed of each): 95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
