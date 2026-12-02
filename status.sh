#!/usr/bin/env bash
# status.sh — check current training status at a glance.
#
# Usage:
#   bash status.sh            # show all runs
#   bash status.sh --watch    # refresh every 30 seconds (Ctrl+C to stop)
#
# Shows for each run:
#   - STATUS (running / done / crashed / pending)
#   - Current epoch / total epochs (parsed from train log)
#   - Best val F1-macro so far
#   - Elapsed time
#   - Last checkpoint age (how long ago last_checkpoint.pth was written)
#   - ETA

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RUNS="$HERE/runs"
LOGS="$RUNS/logs"
CONFIGS="$HERE/configs"

WATCH=false
if [[ "${1:-}" == "--watch" ]]; then
    WATCH=true
fi

# ── Helpers ───────────────────────────────────────────────────────────────────

RED='\033[0;31m'; YELLOW='\033[1;33m'; GREEN='\033[0;32m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

col_status() {
    case "$1" in
        RUNNING)  echo -e "${CYAN}RUNNING${RESET}" ;;
        DONE)     echo -e "${GREEN}DONE   ${RESET}" ;;
        FAILED)   echo -e "${RED}FAILED ${RESET}" ;;
        PENDING)  echo -e "${YELLOW}PENDING${RESET}" ;;
        *)        echo -e "$1" ;;
    esac
}

file_age_seconds() {
    local f="$1"
    if [[ ! -f "$f" ]]; then echo ""; return; fi
    echo $(( $(date +%s) - $(stat -f %m "$f" 2>/dev/null || stat -c %Y "$f" 2>/dev/null) ))
}

seconds_to_human() {
    local s="$1"
    if [[ -z "$s" || "$s" -lt 0 ]]; then echo "—"; return; fi
    printf '%02dh %02dm %02ds' $((s/3600)) $(( (s%3600)/60 )) $((s%60))
}

# Parse current epoch from train log: looks for "Epoch: [X/Y]"
parse_epoch() {
    local logfile="$1"
    [[ ! -f "$logfile" ]] && echo "" && return
    local last
    last=$(grep -oE 'Epoch: \[[0-9]+/[0-9]+\]' "$logfile" 2>/dev/null | tail -1)
    echo "${last:-}"
}

# Parse best val F1 from train log
parse_best_f1() {
    local logfile="$1"
    [[ ! -f "$logfile" ]] && echo "—" && return
    local val
    val=$(grep -oE 'F1-macro: [0-9]+\.[0-9]+' "$logfile" 2>/dev/null | tail -1 | awk '{print $2}')
    echo "${val:-—}"
}

# Parse elapsed time from train log start
parse_elapsed() {
    local logfile="$1"
    [[ ! -f "$logfile" ]] && echo "—" && return
    local start_ts
    # Try to find the first timestamp line (format HH:MM:SS from compat_run logging)
    start_ts=$(grep -oE '^[0-9]{2}:[0-9]{2}:[0-9]{2}' "$logfile" 2>/dev/null | head -1)
    [[ -z "$start_ts" ]] && echo "—" && return
    local now_ts
    now_ts=$(date '+%H:%M:%S')
    # Convert to seconds-since-midnight and diff
    t2s() { IFS=: read h m s <<< "$1"; echo $(( h*3600 + m*60 + s )); }
    local diff=$(( $(t2s "$now_ts") - $(t2s "$start_ts") ))
    [[ "$diff" -lt 0 ]] && diff=$(( diff + 86400 ))  # crossed midnight
    seconds_to_human "$diff"
}

# ETA: given current epoch X of Y, elapsed T seconds
compute_eta() {
    local cur="$1" total="$2" logfile="$3"
    [[ -z "$cur" || -z "$total" || "$cur" -eq 0 ]] && echo "—" && return
    local age
    age=$(file_age_seconds "$logfile")
    [[ -z "$age" ]] && echo "—" && return
    # Rough: assume linear; use log file mtime as proxy for now
    # Better: parse timestamps from log
    local per_epoch=$(( age / cur ))
    local remaining=$(( per_epoch * (total - cur) ))
    seconds_to_human "$remaining"
}

# ── Main render ───────────────────────────────────────────────────────────────

render() {
    clear 2>/dev/null || true
    echo -e "${BOLD}═══════════════════════════════════════════════════════════════════${RESET}"
    echo -e "${BOLD}  RACE Training Status  —  $(date '+%Y-%m-%d %H:%M:%S')${RESET}"
    echo -e "${BOLD}═══════════════════════════════════════════════════════════════════${RESET}"

    # Overall STATUS file
    STATUS_FILE="$LOGS/STATUS"
    if [[ -f "$STATUS_FILE" ]]; then
        echo -e "\n${BOLD}Overall:${RESET}"
        tail -5 "$STATUS_FILE" | while IFS= read -r line; do
            case "$line" in
                ALL_DONE*)   echo -e "  ${GREEN}✓ ALL_DONE${RESET}" ;;
                DONE*)       echo -e "  ${GREEN}✓ $line${RESET}" ;;
                RUNNING*)    echo -e "  ${CYAN}⟳ $line${RESET}" ;;
                FAILED*)     echo -e "  ${RED}✗ $line${RESET}" ;;
                *)           echo -e "  $line" ;;
            esac
        done
    fi

    # Per-run details
    echo -e "\n${BOLD}Per-run details:${RESET}"
    printf "  %-32s %-9s %-14s %-10s %-12s %-12s %-10s\n" \
        "Run" "Status" "Epoch" "Best F1" "Elapsed" "Ckpt age" "ETA"
    echo "  $(printf '%.0s─' {1..100})"

    # Collect all known run names from configs + logs
    all_names=()
    if [[ -d "$CONFIGS" ]]; then
        for f in "$CONFIGS"/train_*.json "$CONFIGS"/smoke_*.json; do
            [[ -f "$f" ]] || continue
            name=$(basename "$f" .json)
            all_names+=("$name")
        done
    fi
    # Also add anything in logs that we might not have a config for
    if [[ -d "$LOGS" ]]; then
        for f in "$LOGS"/*.train.log; do
            [[ -f "$f" ]] || continue
            name=$(basename "$f" .train.log)
            # Add if not already in list
            if ! printf '%s\n' "${all_names[@]}" | grep -qx "$name"; then
                all_names+=("$name")
            fi
        done
    fi

    if [[ ${#all_names[@]} -eq 0 ]]; then
        echo -e "  ${YELLOW}No runs found. Run: bash run_mac.sh smoke_race_1ep${RESET}"
        return
    fi

    for name in "${all_names[@]}"; do
        logfile="$LOGS/${name}.train.log"
        cfg="$CONFIGS/${name}.json"

        # Determine status
        status="PENDING"
        if [[ -f "$STATUS_FILE" ]]; then
            if grep -q "^ALL_DONE" "$STATUS_FILE" || grep -q "^DONE $name" "$STATUS_FILE"; then
                status="DONE"
            elif grep -q "^RUNNING $name" "$STATUS_FILE"; then
                status="RUNNING"
            elif grep -q "^FAILED $name" "$STATUS_FILE"; then
                status="FAILED"
            fi
        fi
        # If log exists but status still PENDING, it may have started
        if [[ "$status" == "PENDING" && -f "$logfile" && -s "$logfile" ]]; then
            status="RUNNING"
        fi

        # Parse epoch info
        epoch_str=$(parse_epoch "$logfile")
        cur_epoch=""; total_epochs=""
        if [[ -n "$epoch_str" ]]; then
            cur_epoch=$(echo "$epoch_str" | grep -oE '\[([0-9]+)/' | tr -d '[/')
            total_epochs=$(echo "$epoch_str" | grep -oE '/([0-9]+)\]' | tr -d '/]')
            epoch_display="${cur_epoch}/${total_epochs}"
        else
            epoch_display="—"
        fi

        # Best F1
        best_f1=$(parse_best_f1 "$logfile")

        # Checkpoint age
        output_dir=""
        if [[ -f "$cfg" ]]; then
            output_dir=$(python3 -c "import json,sys; d=json.load(open('$cfg')); print(d.get('output_dir',''))" 2>/dev/null || true)
        fi
        last_ckpt=""
        if [[ -n "$output_dir" ]]; then
            # output_dir in config is relative to upstream/RACE
            abs_output="$HERE/upstream/RACE/$output_dir"
            last_ckpt="$abs_output/last_checkpoint.pth"
        fi
        ckpt_age_s=$(file_age_seconds "$last_ckpt")
        if [[ -n "$ckpt_age_s" && "$ckpt_age_s" -ge 0 ]]; then
            ckpt_age_display=$(seconds_to_human "$ckpt_age_s")
            # Warn if checkpoint is stale (>10 min) but status says running
            if [[ "$status" == "RUNNING" && "$ckpt_age_s" -gt 600 ]]; then
                ckpt_age_display="${ckpt_age_display}⚠"
            fi
        else
            ckpt_age_display="—"
        fi

        # Elapsed + ETA
        elapsed=$(parse_elapsed "$logfile")
        eta=$(compute_eta "${cur_epoch:-0}" "${total_epochs:-0}" "$logfile")

        printf "  %-32s %-9b %-14s %-10s %-12s %-12s %-10s\n" \
            "$name" \
            "$(col_status "$status")" \
            "$epoch_display" \
            "$best_f1" \
            "$elapsed" \
            "$ckpt_age_display" \
            "$eta"
    done

    # GPU/CPU stats
    echo ""
    echo -e "${BOLD}System:${RESET}"
    # Memory pressure
    mem_free=$(vm_stat 2>/dev/null | awk '/Pages free/ {printf "%.1f GB", $3*4096/1024/1024/1024}')
    echo "  Free memory:  ${mem_free:-—}"
    # Active Python processes
    py_procs=$(pgrep -fl "python.*train\|python.*compat_run" 2>/dev/null | grep -v grep | wc -l | tr -d ' ')
    echo "  Python training processes: ${py_procs}"
    # MPS fallback env
    echo "  PYTORCH_ENABLE_MPS_FALLBACK: ${PYTORCH_ENABLE_MPS_FALLBACK:-not set}"

    # Resume tip
    echo ""
    echo -e "${BOLD}Tips:${RESET}"
    echo "  Resume interrupted run:  bash run_mac.sh train_race_s3407  (--resume auto is default)"
    echo "  Watch mode:              bash status.sh --watch"
    echo "  Live log tail:           tail -f runs/logs/<run>.train.log"
}

# ── Run ───────────────────────────────────────────────────────────────────────

if $WATCH; then
    echo "Watching (Ctrl+C to stop)..."
    while true; do
        render
        echo ""
        echo -e "  ${YELLOW}Refreshing every 30s — Ctrl+C to stop${RESET}"
        sleep 30
    done
else
    render
fi
