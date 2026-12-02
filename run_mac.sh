#!/usr/bin/env bash
# Usage:
#   bash run_mac.sh smoke_race_1ep
#   bash run_mac.sh train_race_s3407
#   bash run_mac.sh train_race_s3407 train_race_s42 train_race_s2025

set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM="$HERE/upstream/RACE"
CONFIGS="$HERE/configs"
LOGS="$HERE/runs/logs"
COMPAT="$HERE/remote/compat_run.py"

export PYTORCH_ENABLE_MPS_FALLBACK=1

mkdir -p "$LOGS"

if [ $# -eq 0 ]; then
    echo "Usage: bash run_mac.sh <config_name> [...]"
    echo ""
    echo "Available configs:"
    ls "$CONFIGS"/*.json 2>/dev/null | xargs -n1 basename | sed 's/.json//'
    exit 1
fi

for NAME in "$@"; do
    CFG="$CONFIGS/${NAME}.json"
    if [ ! -f "$CFG" ]; then
        echo "ERROR: config not found: $CFG"
        echo "Run: python configs/make_configs.py first"
        exit 1
    fi

    echo ""
    echo "=== START $NAME ($(date '+%H:%M:%S')) ==="
    echo "RUNNING $NAME" >> "$LOGS/STATUS"

    cd "$UPSTREAM"

    python "$COMPAT" --config "$CFG" --resume auto \
        2>&1 | tee -a "$LOGS/${NAME}.train.log"

    # Re-evaluate best checkpoint
    OUTPUT_DIR=$(python3 -c "import json; d=json.load(open('$CFG')); print(d['output_dir'])")
    BEST_CKPT="$OUTPUT_DIR/best_model.pth"

    if [ -f "$BEST_CKPT" ]; then
        echo "Re-evaluating best checkpoint with test.py..."
        python test.py \
            --config "$CFG" \
            --checkpoint_path "$BEST_CKPT" \
            2>&1 | tee "$LOGS/${NAME}.test.log"
    fi

    echo "DONE $NAME" >> "$LOGS/STATUS"
    echo "=== DONE $NAME ($(date '+%H:%M:%S')) ==="

    cd "$HERE"
done

echo "ALL_DONE" >> "$LOGS/STATUS"
