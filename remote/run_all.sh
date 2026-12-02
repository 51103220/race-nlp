#!/usr/bin/env bash
# run_all.sh — train one or more configurations sequentially.
#
# Usage:
#   bash run_all.sh <config_name> [<config_name> ...]
#
# Each config_name maps to race/RACE/configs_repro/<name>.json.
# Progress is logged to race/RACE/logs/STATUS.
# Detailed logs go to race/RACE/logs/<name>.train.log and .test.log.
#
# Example — smoke test:
#   bash run_all.sh smoke_race_1ep
#
# Example — full E4+E5 runs:
#   bash run_all.sh train_race_s3407 train_race_s42 train_race_s2025 \
#       train_roberta_last_s3407 train_roberta_last_s42 train_roberta_last_s2025 \
#       train_roberta_full_s3407

set -e

WORKSPACE=/workspace/race/RACE
CONFIGS="$WORKSPACE/configs_repro"
LOGS="$WORKSPACE/logs"

mkdir -p "$LOGS"

if [ $# -eq 0 ]; then
    echo "Usage: bash run_all.sh <config_name> [...]"
    exit 1
fi

for NAME in "$@"; do
    CFG="$CONFIGS/${NAME}.json"
    if [ ! -f "$CFG" ]; then
        echo "ERROR: config not found: $CFG"
        echo "FAILED $NAME" >> "$LOGS/STATUS"
        continue
    fi

    echo "=== START $NAME ==="
    echo "RUNNING $NAME" >> "$LOGS/STATUS"

    cd "$WORKSPACE"
    python compat_run.py --config "$CFG" \
        > "$LOGS/${NAME}.train.log" 2>&1

    # Re-evaluate best checkpoint with official test.py
    OUTPUT_DIR=$(python3 -c "import json; d=json.load(open('$CFG')); print(d['output_dir'])")
    BEST_CKPT="$OUTPUT_DIR/best_model.pth"

    if [ -f "$BEST_CKPT" ]; then
        PYTORCH_ENABLE_MPS_FALLBACK=1 python test.py \
            --config "$CFG" \
            --checkpoint_path "$BEST_CKPT" \
            > "$LOGS/${NAME}.test.log" 2>&1
        # Save train-time metrics for double-softmax check
        cp "$OUTPUT_DIR/train_time_test_metrics.json" \
           "$OUTPUT_DIR/train_time_test_metrics_${NAME}.json" 2>/dev/null || true
    fi

    echo "DONE $NAME" >> "$LOGS/STATUS"
    echo "=== DONE $NAME ==="
done

echo "ALL_DONE" >> "$LOGS/STATUS"
echo "All runs complete."
