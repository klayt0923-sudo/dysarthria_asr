#!/usr/bin/env bash
# =============================================================================
#  Gate B — single-fold GPU smoke (EXP001)
#
#  Locks the run to ONE physical GPU and writes every large artefact outside the
#  repository. Nothing produced here is a scientific result.
#
#  Usage:
#    GPU_INDEX=1 bash experiments/exp_001_baseline/run_gate_b_smoke.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_INDEX="${GPU_INDEX:-1}"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PYTHON="${DSR_PYTHON:?set DSR_PYTHON to the dsr_venv interpreter}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR to the staged whisper-small.en directory}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT to the UASpeech root}"
WORK="${DSR_WORK_DIR:?set DSR_WORK_DIR to the external work directory}"

SMOKE_DIR="$WORK/smoke_exp001"
mkdir -p "$SMOKE_DIR"

echo "=============================================================="
echo " Gate B smoke"
echo "   visible GPU : $CUDA_VISIBLE_DEVICES"
echo "   python      : $PYTHON"
echo "   work dir    : $WORK"
echo "=============================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

"$PYTHON" -m src.exp.gate_b_smoke \
  --model-dir   "$DSR_MODEL_DIR" \
  --manifest    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_manifest.csv.gz" \
  --folds       "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --vocab       "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --audio-root  "$DSR_DATA_ROOT/audio/noisereduce" \
  --audio-root  "$WORK/uasspeech_control_extracted/UASpeech/audio/noisereduce" \
  --fold        fold_00 \
  --seed        42 \
  --steps       12 \
  --train-samples 48 \
  --val-samples   40 \
  --test-samples  60 \
  --out-dir     "$SMOKE_DIR" \
  --pred-out    "$SMOKE_DIR/predictions_smoke.jsonl.gz" \
  --report-out  "$REPO_ROOT/experiments/exp_001_baseline/gate_b_smoke_report.json"

echo
echo "--- recompute from the text file alone (no model) ---"
"$PYTHON" -m src.eval.recompute \
  --preds        "$SMOKE_DIR/predictions_smoke.jsonl.gz" \
  --folds        "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --fold         fold_00 \
  --lexicon-id   uaspeech_full_449 \
  --lexicon-words "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --out          "$SMOKE_DIR/recomputed.json"

echo
echo "--- gate: report must pass, predictions must be blocked ---"
python3 scripts/guard_commit.py --paths \
  "$REPO_ROOT/experiments/exp_001_baseline/gate_b_smoke_report.json" \
  | tail -3 || true
echo "(expect the report to PASS)"
python3 scripts/guard_commit.py --paths "$SMOKE_DIR/predictions_smoke.jsonl.gz" \
  | tail -4 || true
echo "(expect predictions to be BLOCKED)"
