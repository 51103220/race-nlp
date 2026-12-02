#!/usr/bin/env python3
"""
E3: Reproduce the RST rhetorical-relation statistics (paper Section 2.2 / Fig. 2).

For each document in the full 16,000-document dataset:
  - Count the occurrences of each of the 18 RST relation labels at internal nodes.
  - Compute the relative frequency per document (counts / total_relations).

Then for each class k and relation j, compute the Z-score:
  Z_{k,j} = (mean_k(x_j) - global_mean(x_j)) / global_std(x_j)

Outputs:
  runs/C_rst_stats/zscores.csv   — Z-scores (matches paper's Fig. 2)
  runs/C_rst_stats/table1.csv    — pairwise cosine similarities (matches paper's Table 1)
  report_latex/graphics/rst_zscore.pdf  — bar chart (optional)
"""
import json
import pathlib
import collections
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / "data/drive/hart_split"
OUT  = ROOT / "runs/C_rst_stats"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
LABELS = [
    "Attribution", "Background", "Cause", "Comparison", "Condition",
    "Contrast", "Elaboration", "Enablement", "Evaluation", "Explanation",
    "Joint", "Manner-Means", "Same-Unit", "Summary", "Temporal",
    "Textual-Organization", "Topic-Change", "Topic-Comment",
]
CLASSES = ["human_written", "human_ai_polished", "ai_generated", "ai_humanized"]
CLASS_DISPLAY = ["Human-Written", "LLM-Polished", "LLM-Generated", "Humanized"]

def load_all():
    records = []
    for split in SPLITS:
        path = DATA / f"{split}_graph.jsonl"
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records

def extract_relation_counts(rst_tree):
    """Count relation labels at internal (non-leaf) nodes of the RST tree."""
    counts = collections.Counter()
    if not rst_tree:
        return counts
    # RST tree stored as list of nodes; internal nodes have a 'relation' field
    for node in rst_tree:
        rel = node.get("relation", node.get("rel", None))
        if rel and rel.lower() not in ("leaf", "edu", "span", ""):
            # Normalize to coarse label (strip nuclearity suffix NS/SN/NN)
            rel_coarse = rel.split("-")[0].strip()
            # Title-case for consistency
            rel_coarse = rel_coarse.title()
            counts[rel_coarse] += 1
    return counts

def main():
    print("Loading all 16,000 documents...")
    records = load_all()
    print(f"  Loaded {len(records)} records.")

    # Build per-document relative frequency vectors
    all_freqs = {cls: [] for cls in CLASSES}
    group_rel_counts = collections.defaultdict(lambda: collections.Counter())

    for r in records:
        label = r["label"]
        rst = r.get("rst_structure", r.get("rst_tree", []))
        counts = extract_relation_counts(rst)
        total = sum(counts.values()) or 1
        freq = {rel: counts.get(rel, 0) / total for rel in LABELS}
        all_freqs[label].append(freq)
        # For pairwise similarity: accumulate by group_id
        gid = r.get("group_id", r.get("id", ""))
        group_rel_counts[(gid, label)].update(counts)

    # Z-scores
    print("Computing Z-scores...")
    all_docs = [freq for freqs in all_freqs.values() for freq in freqs]
    global_mean = {rel: np.mean([d[rel] for d in all_docs]) for rel in LABELS}
    global_std  = {rel: np.std([d[rel] for d in all_docs]) + 1e-9 for rel in LABELS}

    zscores = {}
    for cls in CLASSES:
        class_mean = {rel: np.mean([d[rel] for d in all_freqs[cls]]) for rel in LABELS}
        zscores[cls] = {rel: (class_mean[rel] - global_mean[rel]) / global_std[rel]
                        for rel in LABELS}

    df_z = pd.DataFrame(zscores, index=LABELS)
    df_z.index.name = "Relation"
    df_z.to_csv(OUT / "zscores.csv")
    print(f"  Wrote {OUT / 'zscores.csv'}")

    # Print top signals
    print("\nTop rhetorical signals (Z-scores):")
    print(f"  {'Relation':<25} {'Human':>8} {'Polished':>10} {'Generated':>11} {'Humanized':>10}")
    for rel in sorted(LABELS, key=lambda r: abs(df_z["human_written"][r]), reverse=True)[:8]:
        vals = [df_z[c][rel] for c in CLASSES]
        print(f"  {rel:<25} " + "  ".join(f"{v:+.3f}".rjust(9) for v in vals))

    # Pairwise cosine similarity (paper's Table 1)
    print("\nComputing pairwise cosine similarities...")

    def to_vec(counts_dict):
        v = np.array([counts_dict.get(r, 0) for r in LABELS], dtype=float)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    # Group source texts by group_id; compare HW source to its variants
    source_vecs = {}
    variant_vecs = collections.defaultdict(dict)
    for (gid, label), counts in group_rel_counts.items():
        vec = to_vec(counts)
        if label == "human_written":
            source_vecs[gid] = vec
        else:
            variant_vecs[gid][label] = vec

    pair_sims = collections.defaultdict(list)
    for gid, src_vec in source_vecs.items():
        for label, tgt_vec in variant_vecs[gid].items():
            sim = float(np.dot(src_vec, tgt_vec))
            pair_sims[("human_written", label)].append(sim)

    # Also LLM-Generated vs variants
    llm_vecs = {gid: v for (gid, lbl), v in
                [(k, group_rel_counts[k]) for k in group_rel_counts]
                if lbl == "ai_generated"
                for gid, lbl in [(k[0], k[1])]}

    rows = []
    print("\n  Reference          Target             Pairs    Mean±Std")
    for (ref, tgt), sims in sorted(pair_sims.items()):
        mean, std = np.mean(sims), np.std(sims)
        rows.append({"reference": ref, "target": tgt,
                     "pairs": len(sims), "mean": mean, "std": std})
        print(f"  {ref:<20} {tgt:<20} {len(sims):5d}    {mean:.2f}±{std:.2f}")

    df_t = pd.DataFrame(rows)
    df_t.to_csv(OUT / "table1.csv", index=False)
    print(f"\n  Wrote {OUT / 'table1.csv'}")

    # Optional: plot bar chart
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 5))
        x = np.arange(len(LABELS))
        width = 0.2
        colors = ["#4472C4", "#ED7D31", "#70AD47", "#FF0000"]
        for i, (cls, color) in enumerate(zip(CLASSES, colors)):
            vals = [zscores[cls][r] for r in LABELS]
            ax.bar(x + i*width, vals, width, label=CLASS_DISPLAY[i], color=color)
        ax.set_xticks(x + width*1.5)
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel("Z-score of relative frequency")
        ax.legend(fontsize=8)
        ax.set_title("RST Relation Z-scores by Class (Fig. 6.1)")
        plt.tight_layout()
        plot_path = OUT / "rst_zscore.pdf"
        plt.savefig(plot_path)
        print(f"\n  Wrote {plot_path}")
    except Exception as e:
        print(f"\n  (Plot skipped: {e})")

    print("\nRST analysis complete.")

if __name__ == "__main__":
    main()
