#!/usr/bin/env bash
# =============================================================================
#  EXP001 Gate C Phase 1 — Stage C1 (fold_00) -> Stage C2 (fold_01..fold_14)
#
#  !! NOT YET WIRED INTO THE WHISPER PATH !!
#  The interruptible engine (src/train/engine.py) is implemented and verified
#  (15/15: interrupted-and-resumed training equals the continuous run to 0.0),
#  but src/train/run_loso_exp001.py still drives its own inline training loop and
#  does NOT yet use the engine, so there is no intra-fold 0.5-epoch checkpointing
#  on this path. Launching this script now would train without the resume
#  guarantee and would not match the code that was tested.
#  Do not run until the engine is wired in and re-verified.
#
#  Usage:
#    CUDA_GPU=1 DSR_PYTHON=... DSR_MODEL_DIR=... DSR_DATA_ROOT=... DSR_WORK_DIR=... \
#      nohup bash experiments/exp_001_baseline/gate_c_phase1/run_phase1.sh \
#      > <EXTERNAL>/exp001_gate_c_phase1/train_stdout.log 2>&1 &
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

PYTHON="${DSR_PYTHON:?set DSR_PYTHON}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT}"
WORK="${DSR_WORK_DIR:?set DSR_WORK_DIR}"
GATE_DIR="$WORK/exp001_gate_c_phase1"
mkdir -p "$GATE_DIR"

echo "=============================================================="
echo " EXP001 Gate C Phase 1 (seed 42, B0-B3)"
echo "   authorization : DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42"
echo "   visible GPU   : $CUDA_VISIBLE_DEVICES"
echo "   work dir      : $GATE_DIR"
echo "=============================================================="

# ---- hardware lock (no '|| true': any failure must abort) -------------------
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv,noheader
python3 - <<'PY'
import os, subprocess, sys
want = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
EXPECTED_UUID = "GPU-ab0020f2"          # physical GPU 1, per authorization
out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.used",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout
for line in out.strip().splitlines():
    parts = [x.strip() for x in line.split(",")]
    idx, name, uuid, mem = parts[0], parts[1], parts[2], parts[3]
    if idx != want:
        continue
    if "RTX 3090" not in name:
        sys.exit(f"ABORT: GPU {idx} is {name}, expected RTX 3090")
    if not uuid.startswith(EXPECTED_UUID):
        sys.exit(f"ABORT: GPU {idx} uuid {uuid} does not match {EXPECTED_UUID}")
    mb = int(mem.split()[0])
    if mb >= 2048:
        sys.exit(f"ABORT: GPU {idx} already holds {mb} MiB; refusing to share")
    print(f"hardware lock OK: GPU {idx} {name} {uuid} {mb} MiB used")
    sys.exit(0)
sys.exit(f"ABORT: GPU {want} not visible")
PY

exec "$PYTHON" -m src.train.run_loso_exp001 \
  --config      "$REPO_ROOT/experiments/exp_001_baseline/gate_c/config_phase1.json" \
  --seed        42 \
  --model-dir   "$DSR_MODEL_DIR" \
  --manifest    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_manifest.csv.gz" \
  --vocab       "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
  --folds       "$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv" \
  --audio-root  "$DSR_DATA_ROOT/audio/noisereduce" \
  --audio-root  "$WORK/uasspeech_control_extracted/UASpeech/audio/noisereduce" \
  --state       "$GATE_DIR/progress_state.json" \
  --preds       "$GATE_DIR/predictions_seed42.jsonl.gz" \
