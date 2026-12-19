#!/usr/bin/env bash
# =============================================================================
# EXP001 Gate C Phase 1 — reproduction entry point (seed 42, 15 folds, B0-B3)
#
# Authorization: DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42
#
# Stages run by run_phase1.sh:
#   C1  fold_00 (B0-B3)  ->  scripts/gate_c1_fold00_checks.py (10 fail-closed checks)
#   C2  fold_01 .. fold_14      (only if the C1 gate passes)
#
# Pinned to physical GPU 1 (UUID-checked in run_phase1.sh). Predictions, the
# ledger and the 0.5-epoch snapshots stay outside the repository.
# The launcher is resumable: a re-run skips every completed (fold, system, seed)
# via <EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/progress_state.json and
# restores an unfinished unit from ckpt_state/<fold>/<system>/ckpt.pt.
#
# Usage:
#   CUDA_GPU=1 DSR_PYTHON=... DSR_MODEL_DIR=... DSR_DATA_ROOT=... DSR_WORK_DIR=... \
#     bash experiments/exp_001_baseline/gate_c_phase1/run.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

: "${DSR_PYTHON:?set DSR_PYTHON to the dsr_venv interpreter}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT}"
: "${DSR_WORK_DIR:?set DSR_WORK_DIR}"
export CUDA_GPU="${CUDA_GPU:-1}"

exec bash "$REPO_ROOT/experiments/exp_001_baseline/gate_c_phase1/run_phase1.sh"
