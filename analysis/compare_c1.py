"""C1: so sánh kết quả đánh giá checkpoint chính thức trên M4 với paper và với log của tác giả.

Dùng:  python analysis/compare_c1.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OURS = ROOT / "runs/C1_official_eval"
AUTH = ROOT / "data/drive/ckpt_2025-12-23_20-44-14"
TEST = ROOT / "data/drive/hart_split/test_graph.jsonl"
CLASSES = ["Human", "Polished", "Generated", "Humanized"]
LABEL2ID = {"human_written": 0, "human_ai_polished": 1, "ai_generated": 2, "ai_humanized": 3}

# Table 2 của paper (RACE, mean ± std trên 3 seed), đơn vị %.
PAPER = {"auroc": (97.99, 0.13), "tpr": [(99.04, 0.40), (83.60, 1.61), (74.18, 0.95), (75.41, 1.03)],
         "tpr_avg": (83.06, 0.57)}


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def tpr_at_fpr(y_bin, score, target=0.01):
    fpr, tpr, _ = roc_curve(y_bin, score)
    ok = np.where(fpr <= target)[0]
    return tpr[ok[-1]] if len(ok) else 0.0


def metrics(probs, y):
    auroc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    tprs = [tpr_at_fpr((y == c).astype(int), probs[:, c]) for c in range(4)]
    return auroc, tprs, float(np.mean(tprs))


def main():
    labels = {}
    for line in open(TEST):
        d = json.loads(line)
        labels[d["item_id"]] = LABEL2ID[d["label"]]

    ours = json.load(open(OURS / "test_predictions.json"))
    ids = [p["id"] for p in ours]
    y = np.array([labels[i] for i in ids])
    logits = np.array([p["logits"] for p in ours])
    probs = softmax(logits)

    auroc, tprs, avg = metrics(probs, y)
    # Mô phỏng lỗi "softmax 2 lần" của train.py để giải thích số trong log tác giả.
    auroc2, tprs2, avg2 = metrics(softmax(probs), y)

    auth_m = json.load(open(AUTH / "test_metrics.json"))
    auth_p = {p["id"]: p for p in json.load(open(AUTH / "test_predictions.json"))}
    agree = np.mean([auth_p[i]["prediction"] == p["prediction"] for i, p in zip(ids, ours)]) if auth_p else float("nan")

    # Bootstrap CI 95% (1000 lần lấy mẫu lại tập test).
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        boots.append(metrics(probs[idx], y[idx])[2])
    lo, hi = np.percentile(boots, [2.5, 97.5])

    print(f"n_test = {len(y)}   class counts = {np.bincount(y).tolist()}")
    print(f"accuracy = {np.mean(probs.argmax(1) == y):.4f}   argmax agreement with authors' predictions = {agree:.4f}\n")
    print(f"{'':34s} {'AUROC':>7s} " + " ".join(f"{c:>10s}" for c in CLASSES) + f" {'Avg':>7s}")
    print(f"{'M4 (test.py, logits) [ours]':34s} {auroc*100:7.2f} " + " ".join(f"{t*100:10.2f}" for t in tprs) + f" {avg*100:7.2f}")
    print(f"{'M4, simulated double-softmax':34s} {auroc2*100:7.2f} " + " ".join(f"{t*100:10.2f}" for t in tprs2) + f" {avg2*100:7.2f}")
    a = [auth_m.get(f"tpr_at_1_fpr_class_{c}", float("nan")) for c in range(4)]
    print(f"{'Authors test_metrics.json (train log)':34s} {auth_m.get('auroc_macro', float('nan'))*100:7.2f} "
          + " ".join(f"{t*100:10.2f}" for t in a) + f" {auth_m.get('tpr_at_1_fpr_macro', float('nan'))*100:7.2f}")
    print(f"{'Paper Table 2 (3-seed mean)':34s} {PAPER['auroc'][0]:7.2f} "
          + " ".join(f"{m:10.2f}" for m, _ in PAPER["tpr"]) + f" {PAPER['tpr_avg'][0]:7.2f}")
    print(f"\nAvg TPR@1%FPR bootstrap 95% CI (ours): [{lo*100:.2f}, {hi*100:.2f}]")


if __name__ == "__main__":
    main()
