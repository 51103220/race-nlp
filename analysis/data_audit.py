"""E1: kiểm tra dữ liệu HART đã chia split do tác giả công bố.

1. Số văn bản theo domain x lớp x split, so với Table 10 của paper.
2. Rò rỉ: số văn bản gốc (group_id) có biến thể nằm ở hơn một split.
3. Câu mở đầu kiểu chatbot của LLM ("Here's ...") trong 200 ký tự đầu, theo lớp.
4. Tỉ lệ văn bản dài hơn 512 token RoBERTa (bị cắt trong RACE).

Dùng:  python analysis/data_audit.py
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/drive/hart_split"
LABELS = ["human_written", "human_ai_polished", "ai_generated", "ai_humanized"]

# Table 10 của paper: (domain, lớp) -> (train, val, test).
PAPER = {
    ("arxiv", "human_written"): (700, 100, 200), ("arxiv", "human_ai_polished"): (700, 100, 200),
    ("arxiv", "ai_generated"): (1229, 174, 352), ("arxiv", "ai_humanized"): (172, 25, 48),
    ("essay", "human_written"): (700, 100, 200), ("essay", "human_ai_polished"): (700, 100, 200),
    ("essay", "ai_generated"): (1220, 175, 349), ("essay", "ai_humanized"): (179, 25, 52),
    ("news", "human_written"): (700, 100, 200), ("news", "human_ai_polished"): (700, 100, 200),
    ("news", "ai_generated"): (1229, 175, 354), ("news", "ai_humanized"): (169, 25, 48),
    ("writing", "human_written"): (700, 100, 200), ("writing", "human_ai_polished"): (700, 99, 201),
    ("writing", "ai_generated"): (1211, 175, 342), ("writing", "ai_humanized"): (191, 27, 54),
}
PREAMBLE = re.compile(r"^\s*(here'?s|here is|sure[,!]|certainly[,!]|below is|"
                      r"i've (revised|rewritten|restructured|polished)|okay[,!])", re.I)


def main():
    counts = collections.defaultdict(lambda: [0, 0, 0])
    group_splits = collections.defaultdict(set)
    texts, labels = [], []
    for i, split in enumerate(["train", "val", "test"]):
        for line in open(DATA / f"{split}_graph.jsonl"):
            d = json.loads(line)
            counts[(d["item_id"].split("-")[0], d["label"])][i] += 1
            group_splits[d["group_id"]].add(split)
            texts.append(d["article"])
            labels.append(d["label"])

    # 1. So với Table 10.
    match = sum(tuple(counts[k]) == v for k, v in PAPER.items())
    print(f"[1] Split sizes: {match}/{len(PAPER)} cells match Table 10 of the paper "
          f"(total {len(texts)} documents)")
    for k, v in PAPER.items():
        if tuple(counts[k]) != v:
            print(f"    mismatch {k}: ours {tuple(counts[k])} vs paper {v}")

    # 2. Rò rỉ giữa các split.
    leak = sum(len(s) > 1 for s in group_splits.values())
    print(f"[2] Leakage: {leak}/{len(group_splits)} source texts ({leak / len(group_splits):.1%}) "
          f"have variants in more than one split")

    # 3. Câu mở đầu kiểu chatbot.
    print("[3] Chat-preamble artefacts (first 200 characters):")
    for lab in LABELS:
        idx = [i for i, l in enumerate(labels) if l == lab]
        hit = sum(bool(PREAMBLE.search(texts[i][:200])) for i in idx)
        print(f"    {lab:18s} {hit:5d}/{len(idx):5d} = {hit / len(idx):.1%}")

    # 4. Văn bản dài hơn 512 token RoBERTa.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    lens = [len(x) for x in tok(texts)["input_ids"]]
    over = sum(n > 512 for n in lens)
    print(f"[4] Longer than 512 RoBERTa tokens: {over}/{len(lens)} = {over / len(lens):.1%} "
          f"(median length {sorted(lens)[len(lens) // 2]} tokens)")


if __name__ == "__main__":
    main()
