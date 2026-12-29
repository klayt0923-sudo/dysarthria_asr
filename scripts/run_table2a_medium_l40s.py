#!/usr/bin/env python3
"""r10 L40S fp16 fallback runner for the missing Table 2A whisper-medium LoRA folds.

The two existing missing units are fold_05 and fold_08 of openai/whisper-medium.en
V1-LoRA.  This script keeps the 4f28b6f8 recipe (LoRA r=8 alpha=16, lr 1e-4,
wd 0.01, backbone 3e-5; fp16; greedy generate(64); EOS delta {0,3,5}; fold_05/
fold_08 whitelist; seed 42) and writes the same per-unit JSON schema as the
16 Kaggle-T4 units.  The two new units are labelled hardware=r10-L40S-fp16;
existing results are never modified.

Modes:
  --mode check   pure CPU: validate args/units and print the two planned commands
  --mode run     run fold_05 and fold_08 sequentially, then merge the 18/18 report
  --mode merge   only rebuild the report from existing roots + out-dir
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDS = ("fold_05", "fold_08")
FAMILY = "whisper"
MODE = "lora"
DEFAULT_MODEL_ID = "openai/whisper-medium.en"


def unit_json(out_dir: Path, fold: str):
    hits = sorted(Path(out_dir).rglob(f"*{fold}_lora.json"))
    return hits[0] if hits else None


def build_unit_cmd(a, fold: str):
    cmd = [sys.executable, "-u", "-m", "src.train.run_table2a_baselines",
           "--family", FAMILY, "--model-id", a.model_id,
           "--fold", fold, "--mode", MODE, "--precision", "fp16",
           "--hardware", a.hardware]
    if a.model_dir:
        cmd += ["--model-dir", str(a.model_dir)]
    for r in a.audio_root:
        cmd += ["--audio-root", str(r)]
    cmd += ["--manifest", str(a.manifest), "--fold-csv", str(a.fold_csv),
            "--bundle-sha-json", str(a.bundle_sha_json),
            "--out-dir", str(a.out_dir), "--device", str(a.device),
            "--eos-deltas", "0,3,5", "--backbone-lr", "3e-5", "--head-lr", "1e-4",
            "--micro-batch", "2", "--grad-accum", "8", "--max-epochs", "10",
            "--patience", "4", "--seed", "42", "--grad-checkpointing",
            "--max-session-seconds", "14400"]
    for r in a.reserved:
        cmd += ["--reserved", str(r)]
    return cmd


def merge_cmd(a):
    cmd = [sys.executable, "-u", str(REPO / "scripts/build_table2a_report.py"),
           "--report-dir", str(a.report_dir)]
    for r in a.existing_root:
        cmd += ["--data-root", str(r)]
    cmd += ["--data-root", str(a.out_dir)]
    if a.mode == "check":
        cmd += ["--check-only"]
    return cmd


def validate_args(a):
    if a.mode in ("run", "merge") and not a.out_dir:
        raise SystemExit("--out-dir required")
    if a.mode == "run":
        if not a.model_dir and not a.model_id:
            raise SystemExit("need --model-id or --model-dir")
        for name in ("manifest", "fold_csv", "bundle_sha_json"):
            if not getattr(a, name):
                raise SystemExit(f"--{name.replace('_', '-')} required")
        if not a.audio_root:
            raise SystemExit("--audio-root required")
        if not a.reserved:
            raise SystemExit("--reserved required")
    if a.mode == "check":
        if not a.existing_root:
            raise SystemExit("--existing-root required")
        for r in a.existing_root:
            if not Path(r).exists():
                raise SystemExit(f"missing existing root: {r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "run", "merge"), default="check")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--existing-root", type=Path, action="append", default=[])
    ap.add_argument("--report-dir", type=Path,
                    default=REPO / "experiments/table_2a_backbones/reports")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--audio-root", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--fold-csv", type=Path, default=None)
    ap.add_argument("--reserved", type=Path, action="append", default=[])
    ap.add_argument("--bundle-sha-json", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hardware", default="r10-L40S-fp16")
    a = ap.parse_args(argv)
    validate_args(a)
    if a.mode == "check":
        cmds = [build_unit_cmd(a, f) for f in FOLDS]
        print(json.dumps({
            "status": "CHECK_ONLY_PASS", "mode": a.mode,
            "folds": list(FOLDS), "hardware": a.hardware,
            "model_id": a.model_id, "precision": "fp16",
            "micro_batch": 2, "grad_accum": 8, "effective_batch": 16,
            "eos_deltas": [0, 3, 5], "max_epochs": 10, "patience": 4, "seed": 42,
            "planned_commands": [[str(x) for x in c] for c in cmds],
            "merge_command": [str(x) for x in merge_cmd(a)],
        }, ensure_ascii=False, indent=2))
        return 0
    if a.mode == "run":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if not a.model_dir:
            env.pop("HF_HUB_OFFLINE", None)
            env.pop("TRANSFORMERS_OFFLINE", None)
        for fold in FOLDS:
            if unit_json(a.out_dir, fold) is not None:
                print(f"[table2a-l40s] skip completed {fold}", flush=True)
                continue
            cmd = build_unit_cmd(a, fold)
            print("[table2a-l40s] RUN", " ".join(str(x) for x in cmd), flush=True)
            rc = subprocess.call([str(x) for x in cmd], cwd=str(REPO), env=env)
            if rc != 0:
                raise SystemExit(f"unit {fold} failed rc={rc}")
            if unit_json(a.out_dir, fold) is None:
                raise SystemExit(f"unit {fold} finished without JSON")
        rc = subprocess.call([str(x) for x in merge_cmd(a)], cwd=str(REPO), env=env)
        raise SystemExit(rc)
    rc = subprocess.call([str(x) for x in merge_cmd(a)], cwd=str(REPO))
    raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
