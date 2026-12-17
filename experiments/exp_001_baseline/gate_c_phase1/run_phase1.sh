#!/usr/bin/env bash
# =============================================================================
#  EXP001 Gate C Phase 1 — Stage C1 (fold_00) -> ten-check gate -> Stage C2
#                            (fold_01 .. fold_14)
#
#  Everything here is fail-closed:
#    * physical GPU 1 only, UUID-checked, and refused if it already holds memory;
#    * a single instance at a time (flock) so a second launch cannot corrupt the
#      ledger or interleave two writers on the prediction file;
#    * 0.5-epoch snapshots at
#      <EXTERNAL>/exp001_gate_c_phase1/ckpt_state/<fold>/<system>/ckpt.pt
#      and restored automatically by the trainer on re-run;
#    * Stage C1 is fold_00 alone: scripts/gate_c1_fold00_checks.py must pass all
#      ten checks before Stage C2 (fold_01..fold_14) is allowed to start;
#    * progress_state.json makes a re-run skip every completed (fold, system,
#      seed), so after a booking window expires the SAME command resumes.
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

PYTHON="${DSR_PYTHON:?set DSR_PYTHON to the dsr_venv interpreter}"
: "${DSR_MODEL_DIR:?set DSR_MODEL_DIR}"
: "${DSR_DATA_ROOT:?set DSR_DATA_ROOT}"
WORK="${DSR_WORK_DIR:?set DSR_WORK_DIR}"

GATE_DIR="$WORK/exp001_gate_c_phase1"
STATE="$GATE_DIR/progress_state.json"
PREDS="$GATE_DIR/predictions_seed42.jsonl.gz"
CKPT="$GATE_DIR/ckpt_state"
CONFIG="$REPO_ROOT/experiments/exp_001_baseline/gate_c/config_phase1.json"
FOLDS_ALL="$REPO_ROOT/experiments/exp_001_baseline/loso_15fold.csv"
FOLDS_C1="$GATE_DIR/folds_stage_c1.csv"
FOLDS_C2="$GATE_DIR/folds_stage_c2.csv"
mkdir -p "$GATE_DIR" "$CKPT"

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=============================================================="
echo " EXP001 Gate C Phase 1 (seed 42, B0-B3)"
echo "   authorization : DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42"
echo "   code commit   : $COMMIT"
echo "   visible GPU   : $CUDA_VISIBLE_DEVICES"
echo "   work dir      : $GATE_DIR"
echo "   snapshots     : ckpt_state/<fold>/<system>/ckpt.pt"
echo "   started       : $(date -Is)"
echo "=============================================================="

# ---- single instance --------------------------------------------------------
exec 9>"$GATE_DIR/train.lock"
if ! flock -n 9; then
    echo "ABORT: another Phase 1 process already holds $GATE_DIR/train.lock" >&2
    exit 1
fi

trap 'echo "[$(date -Is)] interrupted — re-run the same command to resume from ckpt.pt"' INT TERM

# ---- disk guard -------------------------------------------------------------
# A snapshot is the big item: a full-finetune B3 ckpt.pt + best.pt is several GB
# and is rewritten every 0.5 epoch. ckpt_state may be a symlink to another
# filesystem, so the snapshot target is measured on its own -- on this shared node
# the root filesystem can sit at 100% while the big disk is nearly empty.
avail_kb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
A_GATE="$(avail_kb "$GATE_DIR")"
A_CKPT="$(avail_kb "$CKPT")"
if [ "${A_GATE:-0}" -lt 1048576 ]; then
    echo "ABORT: only ${A_GATE} KB free on the gate filesystem; need >= 1 GB for ledger/predictions/logs" >&2
    exit 1
fi
if [ "${A_CKPT:-0}" -lt 10485760 ]; then
    echo "ABORT: only ${A_CKPT} KB free on the snapshot filesystem ($CKPT); need >= 10 GB" >&2
    exit 1
fi
echo "disk OK: gate $((A_GATE / 1024 / 1024)) GB free, snapshots $((A_CKPT / 1024 / 1024)) GB free"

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

# ---- stage fold lists -------------------------------------------------------
head -1 "$FOLDS_ALL" > "$FOLDS_C1"
grep '^fold_00,' "$FOLDS_ALL" >> "$FOLDS_C1"
grep -v '^fold_00,' "$FOLDS_ALL" > "$FOLDS_C2"

n_folds() { tail -n +2 "$1" | cut -d, -f1 | sort -u | wc -l; }
if [ "$(n_folds "$FOLDS_C1")" -ne 1 ] || [ "$(n_folds "$FOLDS_C2")" -ne 14 ]; then
    echo "ABORT: fold split is C1=$(n_folds "$FOLDS_C1") C2=$(n_folds "$FOLDS_C2"), expected 1 + 14" >&2
    exit 1
fi
echo "stage folds: C1=$(n_folds "$FOLDS_C1") ($(tail -n +2 "$FOLDS_C1" | cut -d, -f1 | sort -u | tr '\n' ' '))"
echo "             C2=$(n_folds "$FOLDS_C2") (fold_01..fold_14)"

run_stage() {
    local folds_csv="$1"
    "$PYTHON" -m src.train.run_loso_exp001 \
        --config      "$CONFIG" \
        --seed        42 \
        --model-dir   "$DSR_MODEL_DIR" \
        --manifest    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_manifest.csv.gz" \
        --vocab       "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
        --folds       "$folds_csv" \
        --audio-root  "$DSR_DATA_ROOT/audio/noisereduce" \
        --audio-root  "$WORK/uasspeech_control_extracted/UASpeech/audio/noisereduce" \
        --state       "$STATE" \
        --preds       "$PREDS" \
        --ckpt-root   "$CKPT"
}

echo
echo "=== Stage C1: fold_00 (B0-B3) — started $(date -Is) ==="
run_stage "$FOLDS_C1"

echo
echo "=== Stage C1 gate: ten checks on fold_00 — $(date -Is) ==="
"$PYTHON" "$REPO_ROOT/scripts/gate_c1_fold00_checks.py" \
    --state      "$STATE" \
    --preds      "$PREDS" \
    --ckpt-root  "$CKPT" \
    --lexicon    "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
    --fold       fold_00 \
    --seed       42 \
    --out        "$GATE_DIR/stage_c1_gate.json"
echo "Stage C1 gate PASS -> opening Stage C2"

echo
echo "=== Stage C2: fold_01..fold_14 — started $(date -Is) ==="
run_stage "$FOLDS_C2"

echo
echo "--- independent recompute, no model (fold_00) ---"
"$PYTHON" -m src.eval.recompute \
    --preds         "$PREDS" \
    --folds         "$FOLDS_ALL" \
    --fold          fold_00 \
    --lexicon-id    uaspeech_full_449 \
    --lexicon-words "$REPO_ROOT/experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz" \
    --expect-test-speakers 1 \
    --out           "$GATE_DIR/recomputed_fold00.json"

echo
echo "phase 1 complete $(date -Is); predictions, ledger and snapshots in $GATE_DIR"
