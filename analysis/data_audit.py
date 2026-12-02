#!/usr/bin/env python3
"""
E1: Verify the released HART data split.

Checks:
  1. Split sizes (should match Table 10 of the paper — all 16/16 cells)
  2. Split leakage via group_id (how many source texts have variants in >1 split)
  3. Chat-preamble artifacts (texts starting with LLM chatbot responses)
  4. Token length distribution (how many documents exceed 512 RoBERTa tokens)

Expected output:
  [1] Split sizes: 16/16 cells match (total 16000 documents)
  [2] Leakage: 3029/4000 source texts (75.7%) have variants in more than one split
  [3] Chat-preamble artifacts:
        human_written        3/ 4000 =  0.1%
        human_ai_polished 1017/ 4000 = 25.4%
        ai_generated       792/ 6985 = 11.3%
        ai_humanized        12/ 1015 =  1.2%
  [4] Longer than 512 RoBERTa tokens: 4484/16000 = 28.0% (median length 391 tokens)
"""
import json
import pathlib
import collections
from transformers import RobertaTokenizerFast

DATA = pathlib.Path(__file__).parent.parent / "data/drive/hart_split"

LABEL_MAP = {
    "human_written":    "Human-Written",
    "human_ai_polished":"LLM-Polished",
    "ai_generated":     "LLM-Generated",
    "ai_humanized":     "Humanized",
}

EXPECTED = {
    # (split, label): count  — from Table 10 of the paper
    ("train", "human_written"):     2800,
    ("train", "human_ai_polished"): 2800,
    ("train", "ai_generated"):      4889,
    ("train", "ai_humanized"):       711,
    ("val",   "human_written"):      400,
    ("val",   "human_ai_polished"):  399,
    ("val",   "ai_generated"):       699,
    ("val",   "ai_humanized"):       102,
    ("test",  "human_written"):      800,
    ("test",  "human_ai_polished"):  801,
    ("test",  "ai_generated"):      1397,
    ("test",  "ai_humanized"):       202,
}

PREAMBLE_PATTERNS = [
    "here's", "here is", "sure,", "sure!", "certainly,", "certainly!",
    "below is", "below are", "i've", "i have", "of course",
    "as requested", "here you go", "absolutely",
]

def load_split(name):
    path = DATA / f"{name}_graph.jsonl"
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def check_preamble(text):
    first = text[:200].lower().strip()
    return any(first.startswith(p) for p in PREAMBLE_PATTERNS)

def main():
    splits = {}
    for name in ["train", "val", "test"]:
        splits[name] = load_split(name)

    # [1] Split sizes
    print("[1] Checking split sizes...")
    counts = {}
    matches = 0
    for split, records in splits.items():
        for r in records:
            key = (split, r["label"])
            counts[key] = counts.get(key, 0) + 1
    for key, expected in EXPECTED.items():
        got = counts.get(key, 0)
        ok = got == expected
        if ok:
            matches += 1
        else:
            print(f"  MISMATCH {key}: expected {expected}, got {got}")
    total = sum(len(v) for v in splits.values())
    print(f"  Split sizes: {matches}/16 cells match (total {total} documents)")

    # [2] Leakage via group_id
    print("\n[2] Checking split leakage (group_id)...")
    group_splits = collections.defaultdict(set)
    for split, records in splits.items():
        for r in records:
            gid = r.get("group_id", r.get("id", ""))
            group_splits[gid].add(split)
    all_groups = set(group_splits.keys())
    leaked = sum(1 for v in group_splits.values() if len(v) > 1)
    print(f"  Leakage: {leaked}/{len(all_groups)} source texts ({leaked/len(all_groups)*100:.1f}%) "
          f"have variants in more than one split")

    # [3] Chat-preamble artifacts
    print("\n[3] Checking chat-preamble artifacts (first 200 chars)...")
    preamble_counts = collections.defaultdict(lambda: [0, 0])
    for split, records in splits.items():
        for r in records:
            label = r["label"]
            preamble_counts[label][1] += 1
            if check_preamble(r.get("article", r.get("text", ""))):
                preamble_counts[label][0] += 1
    for label, (n, total) in sorted(preamble_counts.items()):
        print(f"  {label:<25} {n:4d}/{total} = {n/total*100:4.1f}%")

    # [4] Token lengths
    print("\n[4] Checking RoBERTa token lengths...")
    tokenizer = RobertaTokenizerFast.from_pretrained("FacebookAI/roberta-base")
    all_records = [r for recs in splits.values() for r in recs]
    lengths = []
    for r in all_records:
        text = r.get("article", r.get("text", ""))
        ids = tokenizer.encode(text, add_special_tokens=True)
        lengths.append(len(ids))
    over_512 = sum(1 for l in lengths if l > 512)
    median = sorted(lengths)[len(lengths)//2]
    print(f"  Longer than 512 tokens: {over_512}/{len(lengths)} = {over_512/len(lengths)*100:.1f}%")
    print(f"  Median length: {median} tokens")

    print("\nData audit complete.")

if __name__ == "__main__":
    main()
