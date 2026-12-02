#!/usr/bin/env bash
# run_mac.sh — run all experiments locally on Apple Silicon (MPS backend).
#
# Differences from remote/run_all.sh:
#   - Uses MPS device (PYTORCH_ENABLE_MPS_FALLBACK=1)
#   - Runs compat_run.py from the local implementation directory
#   - Paths relative to implementation/
#
# Usage:
#   cd implementation/
#   bash run_mac.sh smoke_race_1ep          # pipeline check (~10 min on M3 Pro)
#   bash run_mac.sh train_race_s3407        # single seed (~8-15 h on M3 Pro)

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

    # Apply MPS patch if not yet applied
    if ! grep -q "MPS support" test.py 2>/dev/null; then
        git apply "$HERE/patches/P3_test_mps_device.patch" 2>/dev/null || true
    fi

    # --resume auto: picks up last_checkpoint.pth if it exists, starts fresh otherwise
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
