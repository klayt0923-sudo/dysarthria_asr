#!/usr/bin/env bash
# =============================================================================
#  EXP001 Gate C — Phase 1 (seed 42), full 15-fold LOSO baseline
#
#  DO NOT RUN until GPT issues the Gate C authorization. Resumable: re-running
#  this script after an interruption skips every completed (fold, system, seed).
#
#  Pinned to physical GPU 1. Predictions, adapter checkpoints and the progress
#  ledger all live OUTSIDE the repository.
#
#  Usage:
#    CUDA_GPU=1 DSR_PYTHON=... DSR_MODEL_DIR=... DSR_DATA_ROOT=... DSR_WORK_DIR=... \
#      bash experiments/exp_001_baseline/gate_c/run_phase1.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

CUDA_GPU="${CUDA_GPU:-1}"
export CUDA_VISIBLE_DEVICES="$CUDA_GPU"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

PYTHON="${DSR_PYTHON:?set DSR_PYTHON to the dsr_venv interpreter}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT}"
WORK="${DSR_WORK_DIR:?set DSR_WORK_DIR}"

GATE_DIR="$WORK/exp001_gate_c"
STATE="$GATE_DIR/progress_state.json"
PREDS="$GATE_DIR/predictions_seed42.jsonl.gz"
CONFIG="$REPO_ROOT/experiments/exp_001_baseline/gate_c/config_phase1.json"
mkdir -p "$GATE_DIR"

echo "=============================================================="
echo " EXP001 Gate C / Phase 1 (seed 42, 15 folds, B0-B3)"
echo "   visible GPU : $CUDA_VISIBLE_DEVICES"
echo "   work dir    : $WORK/exp001_gate_c"
echo "   state       : progress_state.json (resumable)"
echo "   predictions : predictions_seed42.jsonl.gz (external, never committed)"
echo "=============================================================="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

# Refuse to start if the GPU we were given is already carrying someone else's work.
python3 - <<'PY' || { echo "ABORT: target GPU busy or not visible"; exit 1; }
import os, subprocess, sys
want = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout
for line in out.strip().splitlines():
    idx, mem = [x.strip() for x in line.split(",")]
    if idx == want:
        mb = int(mem.split()[0])
        sys.exit(0 if mb < 2048 else 1)
sys.exit(1)
PY

"$PYTHON" -m src.train.run_loso_exp001 \
  --config      "$CONFIG" \
  --seed        42 \
  --model-dir   "$DSR_MODEL_DIR" \
  --manifest    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_manifest.csv.gz" \
  --vocab       "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --folds       "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --audio-root  "$DSR_DATA_ROOT/audio/noisereduce" \
  --audio-root  "$WORK/uasspeech_control_extracted/UASpeech/audio/noisereduce" \
  --state       "$STATE" \
  --preds       "$PREDS"

echo
echo "--- independent recompute (no model) ---"
"$PYTHON" -m src.eval.recompute \
  --preds         "$PREDS" \
  --folds         "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --fold          fold_00 \
  --lexicon-id    uaspeech_full_449 \
  --lexicon-words "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --expect-test-speakers 1 \
  --out           "$GATE_DIR/recomputed_fold00.json"

echo "phase 1 complete; predictions and ledger are in $GATE_DIR"
