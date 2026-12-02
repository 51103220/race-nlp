#!/usr/bin/env bash
# setup.sh — run once on the rented GPU machine to prepare the workspace.
# Ends with "SETUP_OK" on success.
set -e

WORKSPACE=/workspace
REPO_URL=https://github.com/ICTMCG/RACE.git
COMMIT=61ce528
DRIVE_ID=1goJ9F5uXhBTabURr9q23KhbPxiYNFK-8   # Google Drive folder

cd "$WORKSPACE"

echo "[1/5] Installing system packages..."
apt-get update -q && apt-get install -y -q git rsync gdown python3-pip

echo "[2/5] Cloning official RACE repository at commit $COMMIT..."
mkdir -p race
git clone "$REPO_URL" race/RACE
git -C race/RACE checkout "$COMMIT"

echo "[3/5] Installing Python dependencies..."
pip install -q torch torch_geometric transformers scikit-learn numpy \
    pandas pyarrow networkx matplotlib tensorboard tqdm \
    python-dotenv gdown
pip freeze > race/env_gpu.txt

echo "[4/5] Downloading HART data split + checkpoint from Google Drive..."
mkdir -p race/data/drive
gdown --folder "https://drive.google.com/drive/folders/$DRIVE_ID" \
    -O race/data/drive --quiet

echo "[5/5] Pre-loading RoBERTa-base weights..."
python3 -c "from transformers import RobertaModel; RobertaModel.from_pretrained('FacebookAI/roberta-base')"

echo "SETUP_OK"
