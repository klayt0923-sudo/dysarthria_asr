#!/usr/bin/env bash
# =============================================================================
#  Gate B standardized smoke — authorization DSR-EXP001-GATEB-B051109-GPU1
#
#  Hard caps (refuses to start otherwise, and the runner re-checks them):
#     64 training utterances / 16 validation / 32 outer test / 5 optimiser steps
#
#  Pinned to ONE physical GPU. Requires P1P4_COMMIT to be supplied so the
#  artefact set records which code produced it.
#
#  Usage:
#    CUDA_GPU=1 P1P4_COMMIT=$(git rev-parse --short HEAD) \
#    DSR_PYTHON=... DSR_MODEL_DIR=... DSR_DATA_ROOT=... DSR_WORK_DIR=... \
#      bash experiments/exp_001_baseline/smoke_gate_b/run.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

CUDA_GPU="${CUDA_GPU:-1}"
export CUDA_VISIBLE_DEVICES="$CUDA_GPU"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PYTHON="${DSR_PYTHON:?set DSR_PYTHON to the dsr_venv interpreter}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT}"
WORK="${DSR_WORK_DIR:?set DSR_WORK_DIR}"
P1P4_COMMIT="${P1P4_COMMIT:?set P1P4_COMMIT to the commit that carries P1-P4}"

OUT_DIR="$REPO_ROOT/experiments/exp_001_baseline/smoke_gate_b"
PRED_OUT="$WORK/smoke_exp001/predictions_smoke.jsonl.gz"
mkdir -p "$OUT_DIR" "$(dirname "$PRED_OUT")"

echo "=============================================================="
echo " Gate B standardized smoke"
echo "   authorization : DSR-EXP001-GATEB-B051109-GPU1"
echo "   visible GPU   : $CUDA_VISIBLE_DEVICES"
echo "   p1-p4 commit  : $P1P4_COMMIT"
echo "   artefacts     : experiments/exp_001_baseline/smoke_gate_b/"
echo "   predictions   : outside the repository"
echo "=============================================================="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader

"$PYTHON" -m src.exp.gate_b_smoke \
  --model-dir   "$DSR_MODEL_DIR" \
  --manifest    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_manifest.csv.gz" \
  --folds       "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --vocab       "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --audio-root  "$DSR_DATA_ROOT/audio/noisereduce" \
  --audio-root  "$WORK/uasspeech_control_extracted/UASpeech/audio/noisereduce" \
  --fold        fold_00 \
  --seed        42 \
  --steps       5 \
  --train-samples 64 \
  --val-samples   16 \
  --test-samples  32 \
  --ctrl-diag-samples 16 \
  --p1p4-commit "$P1P4_COMMIT" \
  --out-dir     "$OUT_DIR" \
  --pred-out    "$PRED_OUT"

echo
echo "--- independent recompute from predictions only (no model) ---"
"$PYTHON" -m src.eval.recompute \
  --preds         "$PRED_OUT" \
  --folds         "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --fold          fold_00 \
  --lexicon-id    uaspeech_full_449 \
  --lexicon-words "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --expect-test-speakers 1 \
  --out           "$WORK/smoke_exp001/recomputed.json"

echo
echo "--- gate: artefacts pass, predictions are blocked ---"
python3 scripts/guard_commit.py --paths "$OUT_DIR" | tail -3 || true
python3 scripts/guard_commit.py --paths "$PRED_OUT" | tail -3 || true
