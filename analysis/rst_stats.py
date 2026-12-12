"""Thí nghiệm C: tái hiện phân tích động lực của paper (Section 2.2) từ cây RST đã công bố.

- Fig. 2: z-score của tần suất tương đối từng quan hệ RST theo lớp,
          Z_{k,j} = (mean_k(x_j) - mu_j) / sigma_j  (mu, sigma tính trên toàn bộ văn bản).
- Table 1: cosine giữa vector tần suất quan hệ (số đếm) của văn bản tham chiếu và các biến thể
           cùng group_id, trung bình trên mọi cặp (tham chiếu, biến thể) trong cùng nhóm.

Dùng 16.000 văn bản (gộp train/val/test). Kết quả:
  runs/C_rst_stats/{zscores.csv, table1.csv, rst_zscore.pdf}

Dùng:  python analysis/rst_stats.py
"""
import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/drive/hart_split"
OUT = ROOT / "runs/C_rst_stats"
FIG = OUT / "rst_zscore.pdf"

# 18 quan hệ thô của IsaNLP (Appendix A.3 của paper); chuẩn hoá chữ hoa/thường.
RELATIONS = ["Attribution", "Background", "Cause", "Comparison", "Condition", "Contrast",
             "Elaboration", "Enablement", "Evaluation", "Explanation", "Joint", "Manner-Means",
             "Same-unit", "Summary", "Temporal", "Textual-organization", "Topic-Change", "Topic-Comment"]
REL_IDX = {r.lower(): i for i, r in enumerate(RELATIONS)}
CLASSES = [("human_written", "Human-Written"), ("human_ai_polished", "LLM-Polished"),
           ("ai_generated", "LLM-Generated"), ("ai_humanized", "Humanized")]

# Table 1 của paper: (tham chiếu, biến thể) -> (mean, std).
PAPER_T1 = {("human_written", "human_ai_polished"): (0.92, 0.08),
            ("human_written", "ai_generated"): (0.84, 0.12),
            ("human_written", "ai_humanized"): (0.86, 0.12),
            ("ai_generated", "human_written"): (0.84, 0.12),
            ("ai_generated", "human_ai_polished"): (0.89, 0.09),
            ("ai_generated", "ai_humanized"): (0.95, 0.07)}


def relation_counts(tree):
    """Đếm quan hệ ở các nút trong (bỏ lá 'elementary') của cây RST nhị phân."""
    counts = np.zeros(len(RELATIONS))
    stack = [tree]
    while stack:
        node = stack.pop()
        if not node:
            continue
        rel = (node.get("relation") or "").lower()
        if rel in REL_IDX:
            counts[REL_IDX[rel]] += 1
        stack += [node.get("left"), node.get("right")]
    return counts


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else np.nan


def load():
    docs = []
    for split in ["train", "val", "test"]:
        for line in open(DATA / f"{split}_graph.jsonl"):
            d = json.loads(line)
            docs.append((d["group_id"], d["label"], relation_counts(d["rst_structure"])))
    return docs


def zscores(docs):
    labels = np.array([lab for _, lab, _ in docs])
    counts = np.stack([c for _, _, c in docs])
    rel_freq = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    mu, sigma = rel_freq.mean(0), rel_freq.std(0)
    return {lab: (rel_freq[labels == lab].mean(0) - mu) / sigma for lab, _ in CLASSES}


def table1(docs):
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for gid, lab, c in docs:
        groups[gid][lab].append(c)
    rows = []
    for (ref, tgt), (pm, ps) in PAPER_T1.items():
        sims = [cosine(a, b) for g in groups.values() for a in g.get(ref, []) for b in g.get(tgt, [])]
        sims = np.array([s for s in sims if not np.isnan(s)])
        rows.append((ref, tgt, len(sims), sims.mean(), sims.std(), pm, ps))
    return rows


def plot(z):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    width = 0.2
    x = np.arange(len(RELATIONS))
    for i, (lab, name) in enumerate(CLASSES):
        ax.bar(x + (i - 1.5) * width, z[lab], width, label=name)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x, RELATIONS, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Z-score of relative frequency")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)


def main():
    docs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    z = zscores(docs)
    with open(OUT / "zscores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relation"] + [lab for lab, _ in CLASSES])
        for j, r in enumerate(RELATIONS):
            w.writerow([r] + [f"{z[lab][j]:.3f}" for lab, _ in CLASSES])
    rows = table1(docs)
    with open(OUT / "table1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference", "target", "n_pairs", "ours_mean", "ours_std", "paper_mean", "paper_std"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.3f}", f"{r[4]:.3f}", r[5], r[6]])
    plot(z)

    print(f"{len(docs)} documents")
    print("\nZ-scores (selected relations):")
    for r in ["Attribution", "Temporal", "Elaboration", "Cause"]:
        j = RELATIONS.index(r)
        print(f"  {r:12s} " + "  ".join(f"{name}={z[lab][j]:+.2f}" for lab, name in CLASSES))
    print("\nTable 1 (cosine of relation-count vectors):")
    for ref, tgt, n, m, s, pm, ps in rows:
        print(f"  {ref:15s} -> {tgt:18s} n={n:6d}  ours {m:.2f}±{s:.2f}   paper {pm:.2f}±{ps:.2f}")
    print(f"\nwrote {OUT}/zscores.csv, {OUT}/table1.csv, {FIG}")


if __name__ == "__main__":
    main()
