# RACE Reproduction — Implementation

This folder contains everything needed to reproduce the RACE paper (ACL 2026).

## Folder Structure

```
implementation/
├── setup_mac.sh          # one-time setup for Apple Silicon (MPS)
├── run_mac.sh            # run training locally on MPS
├── preflight_test.sh     # sanity-check the full pipeline before training
├── status.sh             # check training progress at a glance
├── eval_checkpoint.py    # evaluate the released checkpoint (E2, ~4 min)
│
├── configs/
│   ├── eval_mac.json     # evaluation config (MPS device, correct backbone ID)
│   ├── make_configs.py   # generate all training configs from RACE.json
│   └── RACE.json         # copied from upstream after setup (base config)
│
├── remote/
│   ├── compat_run.py     # compatibility + resume wrapper (MPS, Sampler API, checkpointing)
│   ├── setup.sh          # GPU machine setup script
│   └── run_all.sh        # run training jobs on a GPU machine
│
├── analysis/
│   ├── data_audit.py     # E1: verify data split sizes, leakage, preambles
│   ├── compare_c1.py     # E2: compare checkpoint eval vs authors' log
│   ├── rst_stats.py      # E3: reproduce RST relation Z-scores (Fig. 6.1)
│   └── aggregate_runs.py # E4/E5: aggregate re-training results
│
├── docs/                 # result writeups
├── upstream/RACE/        # official code (populated by setup)
├── data/drive/           # downloaded data + checkpoint (populated by setup)
└── runs/                 # outputs of every experiment
```

---

## General Setup (any platform)

Requirements: Python 3.10+, git, ~3 GB free disk space.

```bash
cd implementation/

# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install torch torch_geometric transformers \
    scikit-learn numpy pandas pyarrow networkx \
    matplotlib tensorboard tqdm python-dotenv gdown scipy

# 3. Clone the official RACE repo at the pinned commit
git clone https://github.com/ICTMCG/RACE.git upstream/RACE
git -C upstream/RACE checkout 61ce528

# 4. Download HART data + released checkpoint from Google Drive (~1.3 GB)
mkdir -p data/drive
gdown --folder "https://drive.google.com/drive/folders/1goJ9F5uXhBTabURr9q23KhbPxiYNFK-8" \
    -O data/drive

# 5. Generate training configs
cp upstream/RACE/configs/RACE.json configs/RACE.json
python3 configs/make_configs.py
```

> **Linux / CUDA**: install PyTorch with CUDA support first:
> `pip install torch --index-url https://download.pytorch.org/whl/cu121`
> Then set `"device": "cuda"` in your config (already the default).
>
> **Apple Silicon**: use `setup_mac.sh` instead — it handles MPS device patching
> and all compatibility fixes automatically.

---

## Quick Start (Apple Silicon)

```bash
cd implementation/

# 1. One-time setup
bash setup_mac.sh

# 2. Verify the data (E1, ~1 min)
source .venv/bin/activate
python3 analysis/data_audit.py

# 3. Evaluate released checkpoint (E2, ~5 min)
python3 eval_checkpoint.py

# 4. RST relation statistics (E3, ~5 sec)
python3 analysis/rst_stats.py

# 5a. Smoke test — verify training pipeline end-to-end
bash preflight_test.sh

# 5b. Full re-training, one seed (~10h overnight on M3 Pro)
bash run_mac.sh train_race_s3407

# 5c. All three seeds for mean±std (~30h total)
bash run_mac.sh train_race_s3407 train_race_s42 train_race_s2025
```

---

## Expected Results

| Experiment | Expected | Note |
|---|---|---|
| E1 data audit | 16/16 split cells match; 75.7% leakage | |
| E2 checkpoint eval | AUROC 98.79%, Avg TPR@1%FPR **83.42%** | Within paper's 83.06±0.57 |
| E3 RST stats | Human: Attribution↑, LLM: Elaboration↑ | Matches paper Fig. 2 |
| E4 re-train RACE | Avg TPR@1%FPR ~83.06±0.57% | ~10h on M3 Pro per seed |
