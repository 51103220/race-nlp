# RACE Reproduction — Implementation

This folder contains everything needed to reproduce the RACE paper (ACL 2026) on your M3 Pro Mac.

## Folder Structure

```
implementation/
├── setup_mac.sh          # one-time setup: venv, packages, clone repo, download data
├── run_mac.sh            # run training locally on MPS (Apple Silicon)
├── eval_checkpoint.py    # evaluate the released checkpoint (E2, ~4 min)
│
├── configs/
│   ├── eval_mac.json     # evaluation config (MPS device, correct backbone ID)
│   ├── make_configs.py   # generate all training configs from RACE.json
│   └── RACE.json         # copied from upstream after setup (base config)
│
├── patches/
│   └── P3_test_mps_device.patch   # fixes CUDA-only device selection in test.py
│
├── remote/
│   ├── compat_run.py     # PyTorch Sampler API compatibility wrapper
│   ├── setup.sh          # GPU machine setup script (for rented RTX 4090)
│   └── run_all.sh        # run training jobs on GPU machine
│
├── analysis/
│   ├── data_audit.py     # E1: verify data split sizes, leakage, preambles
│   ├── compare_c1.py     # E2: compare checkpoint eval vs authors' log
│   ├── rst_stats.py      # E3: reproduce RST relation Z-scores (Fig. 6.1)
│   └── aggregate_runs.py # E4/E5: aggregate re-training results
│
├── upstream/RACE/        # official code (populated by setup_mac.sh)
├── data/drive/           # downloaded data + checkpoint (populated by setup_mac.sh)
└── runs/                 # outputs of every experiment
```

## Quick Start

```bash
cd implementation/

# 1. One-time setup (~10-15 min including download)
bash setup_mac.sh

# 2. Verify the data (E1, ~1 min)
source .venv/bin/activate
python analysis/data_audit.py

# 3. Evaluate released checkpoint (E2, ~4 min)
python eval_checkpoint.py

# 4. RST relation statistics (E3, ~5 sec)
python analysis/rst_stats.py

# 5a. Smoke test — verify training pipeline works (E4 sanity, ~10 min)
bash run_mac.sh smoke_race_1ep

# 5b. Full re-training with 1 seed (E4, ~8-15 h overnight)
bash run_mac.sh train_race_s3407
```

## Expected Results

| Experiment | Expected | Note |
|---|---|---|
| E1 data audit | 16/16 split cells match; 75.7% leakage | |
| E2 checkpoint eval | AUROC 98.79, Avg TPR@1%FPR **83.42** | Within paper's 83.06±0.57 |
| E3 RST stats | Human: Attribution↑, LLM: Elaboration↑ | Matches paper Fig. 2 |
| E4 re-train RACE | Avg TPR@1%FPR ~83.06±0.57 | ~8-15h on M3 Pro per seed |

## Known Issues to Fix Before Running

1. **Wrong backbone ID**: official config uses `Facebook-AI/roberta-base` (doesn't exist).
   Fixed by `configs/eval_mac.json` and `configs/make_configs.py` → uses `FacebookAI/roberta-base`.

2. **CUDA hardcoded in test.py**: crashes on Mac.
   Fixed by `patches/P3_test_mps_device.patch` (applied automatically by `eval_checkpoint.py`).

3. **Sampler API change**: recent PyTorch removed `Sampler.__init__(dataset)`.
   Fixed by `remote/compat_run.py` wrapper (used by `run_mac.sh` and `remote/run_all.sh`).

4. **AUROC discrepancy**: training script applies softmax twice → inflated AUROC.
   TPR@1%FPR (the main metric) is unaffected. `compare_c1.py` simulates this for verification.

## GPU Rental (optional, for full re-training)

If training locally is too slow, rent an RTX 4090 on RunPod or Vast.ai (~$3-6 total):

```bash
# On your Mac:
scp -P PORT remote/setup.sh remote/run_all.sh root@HOST:/workspace/
ssh -p PORT root@HOST 'bash /workspace/setup.sh'

# Copy configs
ssh -p PORT root@HOST 'mkdir -p /workspace/race/RACE/configs_repro'
scp -P PORT configs/*.json root@HOST:/workspace/race/RACE/configs_repro/
scp -P PORT remote/compat_run.py root@HOST:/workspace/race/RACE/

# Smoke test
ssh -p PORT root@HOST 'cd /workspace && bash run_all.sh smoke_race_1ep'

# Full runs (~8h, all 7 configs)
ssh -p PORT root@HOST 'cd /workspace && nohup bash run_all.sh \
    train_race_s3407 train_race_s42 train_race_s2025 \
    train_roberta_last_s3407 train_roberta_last_s42 \
    train_roberta_last_s2025 train_roberta_full_s3407 > /dev/null 2>&1 &'

# Collect results (destroy machine after to stop billing)
rsync -av -e "ssh -p PORT" --exclude '*.pth' \
    root@HOST:/workspace/race/RACE/results/ runs/gpu/results/
python analysis/aggregate_runs.py runs/gpu/results
```
