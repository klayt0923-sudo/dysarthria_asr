#!/usr/bin/env bash
# =============================================================================
#  exp_000_data_audit — Day-0 纯 CPU 数据侦察（一键复现）
#
#  用法：
#    DSR_DATA_ROOT=/path/to/UASpeech \
#    DSR_CTRL_ROOT=/path/to/extracted_control_audio \   # 可选，若对照组音频单独存放
#    bash experiments/exp_000_data_audit/run_audit.sh
#
#  产出（写入本目录）：
#    dsr_manifest.csv.gz  dsr_speaker_summary.csv  dsr_vocab_freq.csv.gz
#    dsr_data_audit.json  DATA_AUDIT_REPORT.md
#
#  纪律：全程 CUDA_VISIBLE_DEVICES=""，不训练、不开卡、不写原始数据。
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

: "${DSR_DATA_ROOT:?请设置 DSR_DATA_ROOT 指向 UASpeech 数据集根目录}"
DSR_CTRL_ROOT="${DSR_CTRL_ROOT:-}"
WORK_DIR="${DSR_WORK_DIR:-${TMPDIR:-/tmp}/dsr_day0}"
PYTHON="${DSR_PYTHON:-python3}"
OUT_DIR="$REPO_ROOT/experiments/exp_000_data_audit"
PROCS="${DSR_PROCS:-16}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1

mkdir -p "$WORK_DIR" "$OUT_DIR"

echo "=============================================================="
echo " Day-0 data audit"
echo "   data root : $DSR_DATA_ROOT"
echo "   ctrl root : ${DSR_CTRL_ROOT:-<none>}"
echo "   work dir  : $WORK_DIR"
echo "   python    : $PYTHON"
echo "   CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'  (pure CPU)"
echo "=============================================================="

SCAN_ARGS=(--root "$DSR_DATA_ROOT")
if [ -n "$DSR_CTRL_ROOT" ]; then
    SCAN_ARGS+=(--root "$DSR_CTRL_ROOT")
fi

echo "--- step 1/2: acoustic scan ---"
"$PYTHON" -m src.audits.scan_audio \
    "${SCAN_ARGS[@]}" \
    --out "$WORK_DIR/scan.jsonl" \
    --procs "$PROCS"

RUN_ARGS=(
    --data-root "$DSR_DATA_ROOT"
    --scan "$WORK_DIR/scan.jsonl"
    --out-dir "$OUT_DIR"
    --local-manifest "$WORK_DIR/dsr_file_manifest.csv.gz"
)
if [ -n "$DSR_CTRL_ROOT" ]; then
    RUN_ARGS+=(--extra-root "$DSR_CTRL_ROOT")
fi

echo "--- step 2/2: manifest + audit report ---"
"$PYTHON" -m src.audits.run_all "${RUN_ARGS[@]}"

echo
echo "=============================================================="
echo " done. artefacts:"
ls -la "$OUT_DIR"
echo " NOTE: $WORK_DIR/dsr_file_manifest.csv.gz is LOCAL ONLY —"
echo "       it contains full SHA256 for every file and must never be committed."
echo "=============================================================="
