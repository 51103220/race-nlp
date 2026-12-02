#!/usr/bin/env python3
"""
Step 5: Evaluate the released RACE checkpoint on the test set (E2).

This script wraps the official test.py with:
  - Correct HuggingFace backbone identifier (FacebookAI/roberta-base)
  - MPS device support for Apple Silicon
  - Output saved to runs/C1_official_eval/

Run from implementation/ directory:
    python eval_checkpoint.py

Expected result:
    AUROC:         98.79
    Avg TPR@1%FPR: 83.42   (paper reports 83.06+/-0.57 -- this falls within range)
    Label agreement with authors' predictions: 100%
"""
import os
import sys
import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).parent
UPSTREAM = HERE / "upstream/RACE"
DATA = HERE / "data/drive"
RUNS = HERE / "runs/C1_official_eval"
CONFIGS = HERE / "configs"

RUNS.mkdir(parents=True, exist_ok=True)

EVAL_CFG = {
    "test_data_path": str(DATA / "hart_split/test_graph.jsonl"),
    "device": "mps",
    "batch_size": 16,
    "num_workers": 0,
    "graph": {
        "backbone_model_path": "FacebookAI/roberta-base"
    }
}

def find_checkpoint():
    ckpt_dirs = sorted(DATA.glob("ckpt_*"))
    if not ckpt_dirs:
        print("ERROR: No checkpoint directory found in data/drive/")
        print("Run setup_mac.sh first to download the data.")
        sys.exit(1)
    ckpt = ckpt_dirs[0] / "best_model.pth"
    if not ckpt.exists():
        print(f"ERROR: Checkpoint not found: {ckpt}")
        sys.exit(1)
    return ckpt

def apply_mps_patch():
    test_py = UPSTREAM / "test.py"
    if not test_py.exists():
        print("ERROR: upstream/RACE/test.py not found. Run setup_mac.sh first.")
        sys.exit(1)
    content = test_py.read_text()
    if "MPS support" in content:
        return
    patch = HERE / "patches/P3_test_mps_device.patch"
    if patch.exists():
        result = subprocess.run(
            ["git", "apply", str(patch)],
            cwd=UPSTREAM, capture_output=True
        )
        if result.returncode == 0:
            print("  Applied MPS patch to test.py")
        else:
            print(f"  Warning: patch may already be applied: {result.stderr.decode()}")

def main():
    print("=== E2: Evaluating released checkpoint ===\n")

    cfg_path = CONFIGS / "eval_mac.json"
    cfg_path.write_text(json.dumps(EVAL_CFG, indent=2))
    print(f"  Config: {cfg_path}")

    ckpt_path = find_checkpoint()
    print(f"  Checkpoint: {ckpt_path}")

    link = RUNS / "best_model.pth"
    if not link.exists():
        link.symlink_to(ckpt_path)

    apply_mps_patch()

    print(f"\nRunning test.py (takes ~4 min on M3 Pro MPS)...\n")
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    result = subprocess.run(
        [
            sys.executable, "test.py",
            "--config", str(cfg_path),
            "--checkpoint_path", str(link),
        ],
        cwd=UPSTREAM,
        env=env,
    )

    if result.returncode != 0:
        print("\nERROR: test.py failed. Check output above.")
        sys.exit(1)

    print("\n=== Comparing with authors' log ===\n")
    subprocess.run(
        [sys.executable, str(HERE / "analysis/compare_c1.py")],
        cwd=HERE,
    )

if __name__ == "__main__":
    main()
