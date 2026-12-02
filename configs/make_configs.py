#!/usr/bin/env python3
import json
import pathlib

HERE = pathlib.Path(__file__).parent
OFFICIAL = HERE / "RACE.json"
OUT = HERE

BACKBONE = "FacebookAI/roberta-base"
DATA_ROOT = "../../data/drive/hart_split"

BASE = json.loads(OFFICIAL.read_text())
BASE["backbone_model_path"] = BACKBONE
BASE["graph"]["backbone_model_path"] = BACKBONE
BASE["data_path"]      = f"{DATA_ROOT}/train_graph.jsonl"
BASE["val_data_path"]  = f"{DATA_ROOT}/val_graph.jsonl"
BASE["test_data_path"] = f"{DATA_ROOT}/test_graph.jsonl"

def write(name, patch):
    cfg = json.loads(json.dumps(BASE))
    graph_patch = patch.pop("graph", None)
    cfg.update(patch)
    if graph_patch:
        cfg["graph"].update(graph_patch)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(cfg, indent=2))
    print(f"  wrote {path.name}")

print("Generating training configs...")

write("smoke_race_1ep", {
    "seed": 3407,
    "num_epochs": 1,
    "output_dir": "../../runs/smoke_race_1ep",
})

for seed in [3407, 42, 2025]:
    write(f"train_race_s{seed}", {
        "seed": seed,
        "output_dir": f"../../runs/train_race_s{seed}",
    })

for seed in [3407, 42, 2025]:
    write(f"train_roberta_last_s{seed}", {
        "seed": seed,
        "output_dir": f"../../runs/train_roberta_last_s{seed}",
        "model_type": "baseline",
        "loss": {"use_supcon": False},
    })

write("train_roberta_full_s3407", {
    "seed": 3407,
    "output_dir": "../../runs/train_roberta_full_s3407",
    "model_type": "baseline",
    "loss": {"use_supcon": False},
    "graph": {"unfreeze_bert_layers": -1},
})

print("Done. See configs/ for generated files.")
print("\nConfig summary:")
print("  smoke_race_1ep              -> pipeline check (1 epoch)")
print("  train_race_s{3407,42,2025}  -> E4 (RACE as released)")
print("  train_roberta_last_s{...}   -> E5a (last-layer baseline)")
print("  train_roberta_full_s3407    -> E5b (full fine-tuning baseline)")
