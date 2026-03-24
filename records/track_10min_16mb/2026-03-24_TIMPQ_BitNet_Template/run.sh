#!/usr/bin/env bash
# =============================================================================
# run.sh  –  TIMPQ + BitNet  |  End-to-end competition submission runner
#
# Usage (8×H100, leaderboard):
#   bash records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/run.sh
#
# Usage (single GPU smoke test):
#   N_GPUS=1 SMOKE=1 bash records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/run.sh
#
# Environment overrides:
#   N_GPUS           Number of GPUs (default: 8)
#   SEEDS            Space-separated seed list (default: "1337 42 2024")
#   SMOKE            Set to 1 for a quick 50-step smoke run (skips TIMPQ calibration)
#   SKIP_DATA        Set to 1 to skip data download
#   TRAIN_SHARDS     Number of training shards to download (default: 80 → 8B tokens)
#   LOG_DIR          Where per-run log files land (default: <record>/logs)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

# --------------- configurable knobs ---------------
N_GPUS="${N_GPUS:-8}"
SEEDS="${SEEDS:-1337 42 2024}"
SMOKE="${SMOKE:-0}"
SKIP_DATA="${SKIP_DATA:-0}"
TRAIN_SHARDS="${TRAIN_SHARDS:-80}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"

# --------------- derived paths ---------------
DATA_PATH="$REPO_ROOT/data/datasets/fineweb10B_sp1024"
TOKENIZER_PATH="$REPO_ROOT/data/tokenizers/fineweb_1024_bpe.model"
TRAIN_SCRIPT="$SCRIPT_DIR/train_gpt.py"

# --------------- helpers ---------------
log()  { echo "[run.sh] $*"; }
die()  { echo "[run.sh] ERROR: $*" >&2; exit 1; }
hr()   { printf '%0.s=' {1..72}; echo; }

hr
log "TIMPQ + BitNet  –  parameter-golf competition submission"
log "Repo root  : $REPO_ROOT"
log "Record dir : $SCRIPT_DIR"
log "N_GPUS     : $N_GPUS"
log "SEEDS      : $SEEDS"
log "SMOKE      : $SMOKE"
hr

# ─────────────────────────────────────────────────────────────────────────────
# 1. Prerequisites
# ─────────────────────────────────────────────────────────────────────────────
log "Step 1/4 – checking prerequisites"

if ! python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null; then
    die "PyTorch with CUDA support is required. Verify your CUDA drivers (nvidia-smi) and reinstall PyTorch for your CUDA version: https://pytorch.org/get-started/locally/"
fi

python -c "
import torch
v = torch.version.cuda or ''
print(f'  PyTorch {torch.__version__}  CUDA {v}  GPUs available: {torch.cuda.device_count()}')
"

# Install this submission's extra dependencies (ripser / persim / scikit-learn for TIMPQ).
if [ -f "$SCRIPT_DIR/requirements.txt" ]; then
    log "Installing submission requirements …"
    pip install -q -r "$SCRIPT_DIR/requirements.txt"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 2. Data
# ─────────────────────────────────────────────────────────────────────────────
log "Step 2/4 – data preparation"

if [ "$SKIP_DATA" = "1" ]; then
    log "SKIP_DATA=1 – skipping download"
else
    if [ ! -d "$DATA_PATH" ] || [ -z "$(ls -A "$DATA_PATH" 2>/dev/null)" ]; then
        log "Downloading FineWeb sp1024 dataset (train_shards=$TRAIN_SHARDS) …"
        python "$REPO_ROOT/data/cached_challenge_fineweb.py" \
            --variant sp1024 \
            --train-shards "$TRAIN_SHARDS"
    else
        log "Dataset directory already populated – skipping download."
    fi
fi

[ -d "$DATA_PATH" ]         || die "Dataset directory not found: $DATA_PATH"
[ -f "$TOKENIZER_PATH" ]    || die "Tokenizer not found: $TOKENIZER_PATH"
log "Data OK."

# ─────────────────────────────────────────────────────────────────────────────
# 3. Training (3 seeds)
# ─────────────────────────────────────────────────────────────────────────────
log "Step 3/4 – training"
mkdir -p "$LOG_DIR"

# Smoke mode: tiny run for CI / quick sanity checks
if [ "$SMOKE" = "1" ]; then
    ITERATIONS=50
    WARMDOWN_ITERS=10
    VAL_LOSS_EVERY=50
    TRAIN_LOG_EVERY=10
    USE_TIMPQ=0
    log "SMOKE mode: 50 iterations, TIMPQ disabled"
else
    ITERATIONS=20000
    WARMDOWN_ITERS=2000
    VAL_LOSS_EVERY=1000
    TRAIN_LOG_EVERY=200
    USE_TIMPQ=1
fi

BPB_RESULTS=()

for SEED in $SEEDS; do
    RUN_ID="timpq_bitnet_s${SEED}"
    LOG_FILE="$LOG_DIR/${RUN_ID}.log"
    ARTIFACT_DIR="$LOG_DIR/${RUN_ID}"
    mkdir -p "$ARTIFACT_DIR"

    log "─── Seed $SEED  →  $LOG_FILE"

    (
        cd "$ARTIFACT_DIR"
        RUN_ID="$RUN_ID" \
        SEED="$SEED" \
        DATA_PATH="$DATA_PATH" \
        TOKENIZER_PATH="$TOKENIZER_PATH" \
        VOCAB_SIZE=1024 \
        NUM_LAYERS=11 \
        MODEL_DIM=512 \
        NUM_HEADS=8 \
        NUM_KV_HEADS=4 \
        MLP_MULT=2 \
        MLP_LEAKY_SLOPE=0.5 \
        USE_TERNARY=1 \
        USE_TIMPQ="$USE_TIMPQ" \
        TIMPQ_CALIB_SENTENCES=200 \
        TIMPQ_PERTURBATIONS=5 \
        TIMPQ_PERTURB_SCALE=0.01 \
        ITERATIONS="$ITERATIONS" \
        WARMDOWN_ITERS="$WARMDOWN_ITERS" \
        VAL_LOSS_EVERY="$VAL_LOSS_EVERY" \
        TRAIN_LOG_EVERY="$TRAIN_LOG_EVERY" \
        MAX_WALLCLOCK_SECONDS=600 \
        torchrun --standalone --nproc_per_node="$N_GPUS" \
            "$TRAIN_SCRIPT"
    ) 2>&1 | tee "$LOG_FILE"

    # Extract the final val_bpb from the int8+zlib roundtrip line.
    FINAL_BPB=$(grep -oP 'val_bpb:\K[0-9.]+' "$LOG_FILE" | tail -1 || true)
    if [ -z "$FINAL_BPB" ]; then
        log "  WARNING: no val_bpb found in $LOG_FILE – training may have failed"
        FINAL_BPB="N/A"
    fi
    BPB_RESULTS+=("seed=$SEED  val_bpb=$FINAL_BPB")
    log "  → seed $SEED  final val_bpb: $FINAL_BPB"
done

# ─────────────────────────────────────────────────────────────────────────────
# 4. Summary
# ─────────────────────────────────────────────────────────────────────────────
log "Step 4/4 – results summary"
hr
log "TIMPQ + BitNet  run complete"
for r in "${BPB_RESULTS[@]}"; do
    log "  $r"
done
hr

# Compute mean if all three seeds ran successfully (requires python / awk).
if [ ${#BPB_RESULTS[@]} -ge 2 ]; then
    python - <<'PYEOF'
import re, sys, os, glob

log_dir = os.environ.get("LOG_DIR", "")
if not log_dir:
    sys.exit(0)

bpbs = []
for f in sorted(glob.glob(os.path.join(log_dir, "*.log"))):
    vals = re.findall(r"val_bpb:([0-9.]+)", open(f).read())
    if vals:
        bpbs.append(float(vals[-1]))

if len(bpbs) >= 2:
    mean = sum(bpbs) / len(bpbs)
    import statistics
    std = statistics.stdev(bpbs) if len(bpbs) > 1 else 0.0
    print(f"[run.sh]   mean val_bpb: {mean:.4f}  std: {std:.4f}  (n={len(bpbs)})")
PYEOF
fi

log "Logs and artifacts in: $LOG_DIR"
log "Done."
