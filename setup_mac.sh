#!/usr/bin/env bash
# setup_mac.sh — one-time setup for reproducing RACE on Apple Silicon.
# Run this from the implementation/ directory.
#
# What it does:
#   1. Creates a Python venv at .venv/
#   2. Installs all required packages (no CUDA packages needed)
#   3. Clones the official RACE repo at the pinned commit
#   4. Downloads data + checkpoint from Google Drive (~1.3 GB)
#   5. Generates training configuration files
#
# Usage:
#   cd implementation/
#   bash setup_mac.sh

set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

echo "============================================"
echo "  RACE Reproduction Setup — Apple Silicon  "
echo "============================================"

# 1. Python venv
echo ""
echo "[1/5] Creating Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate

# 2. Install packages
echo ""
echo "[2/5] Installing Python packages..."
pip install -q --upgrade pip
pip install -q torch torch_geometric transformers \
    scikit-learn numpy pandas pyarrow networkx \
    matplotlib tensorboard tqdm python-dotenv gdown scipy
echo "  Packages installed."
pip freeze > env_mac.txt
echo "  Versions saved to env_mac.txt"

# 3. Clone official RACE repo
echo ""
echo "[3/5] Cloning official RACE repository (commit 61ce528)..."
if [ ! -d "upstream/RACE/.git" ]; then
    git clone https://github.com/ICTMCG/RACE.git upstream/RACE
fi
git -C upstream/RACE checkout 61ce528
echo "  Cloned at commit 61ce528."

# 4. Download data + checkpoint
echo ""
echo "[4/5] Downloading HART data split + checkpoint from Google Drive..."
echo "  (This is ~1.3 GB — may take 5-15 minutes depending on connection)"
mkdir -p data/drive
DRIVE_ID="1goJ9F5uXhBTabURr9q23KhbPxiYNFK-8"
gdown --folder "https://drive.google.com/drive/folders/$DRIVE_ID" \
    -O data/drive --quiet || {
    echo ""
    echo "  WARNING: gdown failed. Download manually from:"
    echo "  https://drive.google.com/drive/folders/$DRIVE_ID"
    echo "  and place contents in: $HERE/data/drive/"
}

# 5. Generate training configs
echo ""
echo "[5/5] Generating training configurations..."
# Copy official RACE.json as base if it exists
if [ -f "upstream/RACE/configs/RACE.json" ]; then
    cp upstream/RACE/configs/RACE.json configs/RACE.json
fi
python configs/make_configs.py

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "  1. Verify data:    python analysis/data_audit.py"
echo "  2. Eval checkpoint: bash run_mac.sh (after Step 5 in the guide)"
echo "  3. Smoke test:     bash run_mac.sh smoke_race_1ep"
echo "  4. Full training:  bash run_mac.sh train_race_s3407  (~8-15h)"
echo ""
echo "See README.md for the full step-by-step guide."
