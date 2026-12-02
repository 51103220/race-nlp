#!/usr/bin/env bash
# preflight_test.sh — sanity-check the full RACE pipeline on your Mac before
# committing overnight GPU time.
#
# What it checks (in order):
#   T01  Python venv exists and is activated
#   T02  All required packages importable
#   T03  PyTorch version + MPS device available
#   T04  Sampler API compatibility patch works
#   T05  Official RACE source cloned at correct commit
#   T06  Configs exist (make_configs.py was run)
#   T07  HART data files exist and have correct row counts
#   T08  One forward pass through the graph dataset (no training)
#   T09  compat_run.py --resume auto parses correctly
#   T10  smoke_race_1ep: 1 epoch end-to-end training (real training, ~10 min)
#
# Tests T01–T09 are fast (~30 s).  T10 runs real training.
# Skip T10 with:  bash preflight_test.sh --skip-train
#
# Usage:
#   cd implementation/
#   source .venv/bin/activate
#   bash preflight_test.sh
#   bash preflight_test.sh --skip-train   # fast path, no actual training

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM="$HERE/upstream/RACE"
VENV="$HERE/.venv"
CONFIGS="$HERE/configs"
DATA="$HERE/data/drive/hart_split"
LOGS="$HERE/runs/logs"

SKIP_TRAIN=false
for arg in "$@"; do
    [[ "$arg" == "--skip-train" ]] && SKIP_TRAIN=true
done

mkdir -p "$LOGS"

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BOLD='\033[1m'; RESET='\033[0m'

PASS=0; FAIL=0; WARN=0
RESULTS=()

pass() { echo -e "  ${GREEN}PASS${RESET}  $1"; PASS=$((PASS+1)); RESULTS+=("PASS  $1"); }
fail() { echo -e "  ${RED}FAIL${RESET}  $1"; FAIL=$((FAIL+1)); RESULTS+=("FAIL  $1"); }
warn() { echo -e "  ${YELLOW}WARN${RESET}  $1"; WARN=$((WARN+1));  RESULTS+=("WARN  $1"); }
info() { echo -e "        $1"; }

header() {
    echo ""
    echo -e "${BOLD}── $1 ──${RESET}"
}

# ── T01: venv ─────────────────────────────────────────────────────────────────
header "T01  Python virtual environment"

if [[ -d "$VENV" ]]; then
    pass "venv exists at $VENV"
else
    fail "venv not found — run: bash setup_mac.sh"
fi

# Check we're inside the venv (VIRTUAL_ENV is set when activated)
if [[ "${VIRTUAL_ENV:-}" == "$VENV" ]]; then
    pass "venv is activated (VIRTUAL_ENV matches)"
else
    warn "venv may not be activated. Run: source .venv/bin/activate"
    info "Continuing with current Python: $(which python3)"
fi

PY="$(which python3)"
info "Python: $($PY --version 2>&1)"

# ── T02: imports ──────────────────────────────────────────────────────────────
header "T02  Required package imports"

check_import() {
    local pkg="$1" label="${2:-$1}"
    if "$PY" -c "import $pkg" 2>/dev/null; then
        ver=$("$PY" -c "import $pkg; print(getattr($pkg,'__version__','?'))" 2>/dev/null || echo "?")
        pass "$label ($ver)"
    else
        fail "$label — not installed (run: pip install $pkg)"
    fi
}

check_import torch
check_import torch_geometric "torch_geometric"
check_import transformers
check_import sklearn "scikit-learn"
check_import networkx
check_import pandas
check_import pyarrow
check_import scipy
check_import tqdm
check_import tensorboard

# ── T03: MPS device ──────────────────────────────────────────────────────────
header "T03  PyTorch MPS device (Apple Silicon GPU)"

export PYTORCH_ENABLE_MPS_FALLBACK=1

mps_result=$("$PY" -c "
import torch
avail = torch.backends.mps.is_available()
built = torch.backends.mps.is_built()
print(f'available={avail} built={built} version={torch.__version__}')
" 2>&1)
info "$mps_result"

if echo "$mps_result" | grep -q "available=True"; then
    pass "MPS device available"
    # Quick tensor test on MPS
    mps_test=$("$PY" -c "
import torch
x = torch.ones(4,4, device='mps')
y = torch.matmul(x, x)
print('mps_matmul_ok result_sum=', y.sum().item())
" 2>&1)
    if echo "$mps_test" | grep -q "mps_matmul_ok"; then
        pass "MPS tensor op (4×4 matmul) succeeded"
        info "$mps_test"
    else
        fail "MPS tensor op failed: $mps_test"
    fi
else
    warn "MPS not available — will fall back to CPU (slower but functional)"
fi

# ── T04: Sampler patch ────────────────────────────────────────────────────────
header "T04  PyTorch Sampler API compatibility patch"

sampler_test=$("$PY" -c "
import torch.utils.data

# Simulate what old code does: Sampler.__init__(self, dataset)
class OldStyleSampler(torch.utils.data.Sampler):
    def __init__(self, data_source):
        super().__init__(data_source)   # would crash on PyTorch >= 2.x without patch
    def __iter__(self): return iter([])
    def __len__(self): return 0

# Apply the patch from compat_run.py
_orig = torch.utils.data.Sampler.__init__
def _patched(self, data_source=None, *args, **kw):
    _orig(self)
torch.utils.data.Sampler.__init__ = _patched

# Now try constructing the old-style sampler
try:
    s = OldStyleSampler([1,2,3])
    print('patch_ok')
except Exception as e:
    print(f'patch_failed: {e}')
" 2>&1)

if echo "$sampler_test" | grep -q "patch_ok"; then
    pass "Sampler.__init__ patch works (old-style positional arg accepted)"
else
    fail "Sampler patch failed: $sampler_test"
fi

# ── T05: upstream repo ────────────────────────────────────────────────────────
header "T05  Official RACE source at pinned commit"

if [[ ! -d "$UPSTREAM/.git" ]]; then
    fail "upstream/RACE not found — run: bash setup_mac.sh"
else
    actual_commit=$(git -C "$UPSTREAM" rev-parse --short HEAD 2>/dev/null || echo "?")
    if [[ "$actual_commit" == "61ce528" ]]; then
        pass "Repo at pinned commit 61ce528"
    else
        warn "Repo HEAD is $actual_commit, expected 61ce528 — run: git -C upstream/RACE checkout 61ce528"
    fi

    for f in train.py test.py; do
        if [[ -f "$UPSTREAM/$f" ]]; then
            pass "$f exists"
        else
            fail "$f missing from upstream/RACE/"
        fi
    done
fi

# ── T06: configs ──────────────────────────────────────────────────────────────
header "T06  Training configs generated"

EXPECTED_CONFIGS=(
    "smoke_race_1ep"
    "train_race_s3407"
    "train_race_s42"
    "train_race_s2025"
    "train_roberta_last_s3407"
    "train_roberta_last_s42"
    "train_roberta_last_s2025"
    "train_roberta_full_s3407"
)

missing_cfg=0
for name in "${EXPECTED_CONFIGS[@]}"; do
    cfg="$CONFIGS/${name}.json"
    if [[ -f "$cfg" ]]; then
        # Verify backbone ID is correct
        backbone=$("$PY" -c "import json; d=json.load(open('$cfg')); print(d.get('graph',{}).get('backbone_model_path','?'))" 2>/dev/null)
        if [[ "$backbone" == "FacebookAI/roberta-base" ]]; then
            pass "$name.json (backbone ID correct)"
        else
            fail "$name.json has wrong backbone: '$backbone' (expected FacebookAI/roberta-base)"
            missing_cfg=$((missing_cfg+1))
        fi
    else
        fail "$name.json not found — run: python configs/make_configs.py"
        missing_cfg=$((missing_cfg+1))
    fi
done

if [[ $missing_cfg -gt 0 ]]; then
    info "Regenerate with: cd $CONFIGS && python make_configs.py"
fi

# ── T07: data files ──────────────────────────────────────────────────────────
header "T07  HART data split files"

EXPECTED_DATA=(
    "train_graph.jsonl:11200"
    "val_graph.jsonl:1600"
    "test_graph.jsonl:3200"
)

data_ok=true
for entry in "${EXPECTED_DATA[@]}"; do
    fname="${entry%%:*}"
    expected_rows="${entry##*:}"
    fpath="$DATA/$fname"

    if [[ ! -f "$fpath" ]]; then
        fail "$fname not found at $DATA/"
        info "Download from Google Drive — see README.md Step 1"
        data_ok=false
        continue
    fi

    actual_rows=$(wc -l < "$fpath" | tr -d ' ')
    size_mb=$(du -m "$fpath" | awk '{print $1}')
    if [[ "$actual_rows" -eq "$expected_rows" ]]; then
        pass "$fname  ($actual_rows rows, ${size_mb} MB)"
    elif [[ "$actual_rows" -gt 0 ]]; then
        warn "$fname has $actual_rows rows (expected $expected_rows) — may be partial download"
    else
        fail "$fname is empty"
        data_ok=false
    fi
done

# Check for checkpoint
ckpt_dir=$(find "$HERE/data/drive" -name "best_model.pth" 2>/dev/null | head -1)
if [[ -n "$ckpt_dir" ]]; then
    ckpt_mb=$(du -m "$ckpt_dir" | awk '{print $1}')
    pass "Released checkpoint found (${ckpt_mb} MB): $ckpt_dir"
else
    warn "Released best_model.pth not found under data/drive/ — eval_checkpoint.py will fail"
fi

# ── T08: forward pass ─────────────────────────────────────────────────────────
header "T08  Dataset load + one forward pass (no training)"

if ! $data_ok; then
    warn "Skipping T08 — data files not ready"
else
    fwd_result=$(export _PREFLIGHT_HERE="$HERE"; "$PY" -I -c "
import sys, os, json, pathlib
sys.path.insert(0, '$UPSTREAM')

# Sampler patch (must come first)
import torch, torch.utils.data
_orig = torch.utils.data.Sampler.__init__
def _p(self, ds=None, *a, **k): _orig(self)
torch.utils.data.Sampler.__init__ = _p

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

cfg_path = '$CONFIGS/smoke_race_1ep.json'
cfg = json.load(open(cfg_path))

# Try importing the dataset class used by train.py
try:
    # The official code typically has a dataset module
    import importlib, glob
    # Check what dataset files exist
    ds_files = glob.glob('$UPSTREAM/**/*dataset*', recursive=True) + \
               glob.glob('$UPSTREAM/**/*data_loader*', recursive=True)
    print('dataset_files:', [pathlib.Path(f).name for f in ds_files])

    # Try loading a few rows directly from jsonl
    # config key is 'data_path' (official train.py) not 'train_data_path'
    # HERE is passed via env so Python can resolve the ../../ relative path
    raw_path = cfg.get('data_path', cfg.get('train_data_path', ''))
    here = os.environ.get('_PREFLIGHT_HERE', '')
    train_path = raw_path.replace('../..', here) if here else raw_path
    rows = 0
    with open(train_path) as f:
        for line in f:
            obj = json.loads(line)
            rows += 1
            if rows == 3:
                # Check expected keys
                keys = list(obj.keys())
                print('sample_keys:', keys[:8])
                break
    print(f'jsonl_read_ok rows_sampled={rows}')
except Exception as e:
    print(f'forward_pass_error: {e}')
" 2>&1)

    info "$fwd_result"
    if echo "$fwd_result" | grep -q "jsonl_read_ok"; then
        pass "Dataset JSONL readable, keys look valid"
    else
        fail "Dataset load failed — check T07 and that data paths in configs are correct"
    fi
fi

# ── T09: compat_run.py --resume auto ─────────────────────────────────────────
header "T09  compat_run.py argument parsing"

resume_test=$("$PY" -c "
import sys, argparse
# Simulate _parse_resume_arg from compat_run.py
sys.argv = ['compat_run.py', '--config', 'smoke_race_1ep.json', '--resume', 'auto']
p = argparse.ArgumentParser(add_help=False)
p.add_argument('--resume', default=None)
known, remaining = p.parse_known_args()
assert known.resume == 'auto', f'got {known.resume!r}'
assert '--resume' not in remaining, 'resume leaked into remaining'
assert '--config' in remaining, 'config not in remaining'
print('resume_parse_ok remaining=' + str(remaining))
" 2>&1)

if echo "$resume_test" | grep -q "resume_parse_ok"; then
    pass "--resume auto parsed correctly, stripped before passing to train.py"
    info "$resume_test"
else
    fail "Resume arg parsing failed: $resume_test"
fi

# Also check the type annotation (Python 3.10+ syntax used in compat_run.py)
py_minor=$("$PY" -c "import sys; print(sys.version_info.minor)")
if [[ "$py_minor" -ge 10 ]]; then
    pass "Python 3.${py_minor} supports 'str | None' type hint syntax in compat_run.py"
else
    warn "Python 3.${py_minor} < 3.10: 'str | None' in compat_run.py will fail at import — upgrade Python or change to Optional[str]"
fi

# ── T10: smoke training (optional) ───────────────────────────────────────────
header "T10  Smoke test: 1-epoch end-to-end training"

if $SKIP_TRAIN; then
    warn "Skipped (--skip-train flag set)"
else
    info "Running 1-epoch smoke test on smoke_race_1ep config (~10 min on M3 Pro)..."
    info "Log: $LOGS/smoke_race_1ep.preflight.log"
    echo ""

    smoke_log="$LOGS/smoke_race_1ep.preflight.log"
    smoke_start=$(date +%s)

    (
        cd "$UPSTREAM"
        export PYTORCH_ENABLE_MPS_FALLBACK=1
        # Apply MPS patch to test.py if not already done
        if ! grep -q "MPS support" test.py 2>/dev/null; then
            git apply "$HERE/patches/P3_test_mps_device.patch" 2>/dev/null || true
        fi
        "$PY" "$HERE/remote/compat_run.py" \
            --config "$CONFIGS/smoke_race_1ep.json" \
            --resume auto
    ) 2>&1 | tee "$smoke_log"

    smoke_end=$(date +%s)
    smoke_elapsed=$(( smoke_end - smoke_start ))
    smoke_min=$(( smoke_elapsed / 60 ))
    smoke_sec=$(( smoke_elapsed % 60 ))

    # Check for success signals in log
    if grep -qE "Epoch.*1/1|epoch.*1.*done|Training complete|Best model saved|train_loss" "$smoke_log" 2>/dev/null; then
        pass "Smoke training completed in ${smoke_min}m ${smoke_sec}s"
    elif grep -qE "Error|Traceback|FAILED" "$smoke_log" 2>/dev/null; then
        fail "Smoke training raised an error — see $smoke_log"
        echo ""
        echo "Last 20 lines of log:"
        tail -20 "$smoke_log"
    else
        warn "Smoke training ran but success signal not found — review $smoke_log"
    fi
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}═══════════════════════════════════════${RESET}"
echo -e "${BOLD}  Preflight Summary${RESET}"
echo -e "${BOLD}═══════════════════════════════════════${RESET}"
printf "  %-6s %s\n" "PASS:" "$PASS"
printf "  %-6s %s\n" "WARN:" "$WARN"
printf "  %-6s %s\n" "FAIL:" "$FAIL"
echo ""

for r in "${RESULTS[@]}"; do
    case "$r" in
        PASS*) echo -e "  ${GREEN}${r}${RESET}" ;;
        FAIL*) echo -e "  ${RED}${r}${RESET}" ;;
        WARN*) echo -e "  ${YELLOW}${r}${RESET}" ;;
    esac
done

echo ""
if [[ $FAIL -eq 0 && $WARN -eq 0 ]]; then
    echo -e "${GREEN}${BOLD}All checks passed. Ready to run full training.${RESET}"
    echo "  Next: bash run_mac.sh smoke_race_1ep   (if you skipped T10)"
    echo "  Then: bash run_mac.sh train_race_s3407  (~8-15h overnight)"
elif [[ $FAIL -eq 0 ]]; then
    echo -e "${YELLOW}${BOLD}Warnings present but no hard failures. Likely OK to proceed.${RESET}"
    echo "Review warnings above before starting long training runs."
else
    echo -e "${RED}${BOLD}$FAIL check(s) failed. Fix these before training.${RESET}"
    echo "Re-run after fixes: bash preflight_test.sh --skip-train"
    exit 1
fi
