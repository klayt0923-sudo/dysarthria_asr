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
import hashlib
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


REV = "2e98eb6279edf5095af0c8dedb36bdec0acd172b"
WEIGHTS = {
    "model.safetensors": "8f731340f569588236c21f794c33e83b7cc5a297511d2bdc30117ea969004311",
    "pytorch_model.bin": "9cab9e33c423511099b0f7b9b8f54eb37c5acfdbdd1e363765621b6cec24657c",
}


def checked_snapshot(root):
    root = Path(root)
    for name in ("config.json", "generation_config.json", "preprocessor_config.json",
                 "tokenizer_config.json", "vocab.json", "merges.txt"):
        if not (root / name).is_file() or not (root / name).stat().st_size:
            raise ValueError("incomplete medium.en cache: " + name)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if [cfg.get(k) for k in ("d_model", "encoder_layers", "decoder_layers", "vocab_size")] != [1024, 24, 24, 51864]:
        raise ValueError("not whisper-medium.en")
    for name, sha in WEIGHTS.items():
        if (root / name).is_file():
            h = hashlib.sha256()
            with (root / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != sha:
                raise ValueError("wrong or truncated medium.en weights")
            return root.resolve()
    raise ValueError("missing medium.en weights")


def resolve_model(model_dir):
    if model_dir:
        return checked_snapshot(model_dir)
    # Import after clearing offline flags, then use the same verified local files for both folds.
    flags = {k: os.environ.pop(k, None) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        from huggingface_hub import snapshot_download
        kw = dict(repo_id=DEFAULT_MODEL_ID, revision=REV,
                  allow_patterns=["*.json", "merges.txt", "model.safetensors"])
        try:
            cached = snapshot_download(**kw, local_files_only=True)
        except FileNotFoundError:
            cached = None
        if cached:
            try:
                return checked_snapshot(cached)
            except (ValueError, OSError):
                pass  # A snapshot directory can exist before all files are downloaded.
        return checked_snapshot(snapshot_download(**kw, force_download=bool(cached)))
    finally:
        os.environ.update({k: v for k, v in flags.items() if v is not None})


def unit_json(out_dir: Path, fold: str):
    name = f"table2a_whisper_openai__whisper-medium.en_{fold}_lora.json"
    p = out_dir / name
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if p.is_symlink() or (d["family"], d["model_id"], d["mode"], d["fold"]) != (
            FAMILY, DEFAULT_MODEL_ID, MODE, fold):
        raise ValueError("wrong unit at medium LoRA output path")
    return p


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


def merge_cmd(a, preflight=False):
    cmd = [sys.executable, "-u", str(REPO / "scripts/build_table2a_report.py"),
           "--report-dir", str(a.report_dir)]
    for r in a.existing_root:
        cmd += ["--data-root", str(r)]
    cmd += ["--data-root", str(a.out_dir)]
    if a.bundle_sha_json:
        cmd += ["--bundle-sha-json", str(a.bundle_sha_json)]
    if preflight:
        cmd += ["--check-only", "--preflight"]
    if getattr(a, "digest", None):
        cmd += ["--kaggle-digest", a.digest]
    return cmd


def validate_args(a):
    for name in ("out_dir", "report_dir", "model_dir", "manifest", "fold_csv", "bundle_sha_json"):
        if getattr(a, name):
            setattr(a, name, getattr(a, name).resolve())
    for name in ("existing_root", "audio_root", "reserved"):
        setattr(a, name, [p.resolve() for p in getattr(a, name)])
    if not a.out_dir or not a.existing_root or not all(p.is_dir() for p in a.existing_root):
        raise SystemExit("need --out-dir and existing --existing-root directories")
    if a.mode == "merge":
        return
    if not (a.manifest and a.fold_csv and a.bundle_sha_json and a.audio_root and a.reserved
            and all(p.is_dir() for p in a.audio_root)):
        raise SystemExit("missing manifest, folds, bundles, audio root or reserved list")
    if not (a.device == "cuda" or a.device.startswith("cuda:")):
        raise SystemExit("L40S fp16 requires CUDA")
    sys.path.insert(0, str(REPO / "scripts"))
    import package_dataset_v2 as pkg
    manifest = pkg.load_manifest(a.manifest)
    roles, _ = pkg.load_fold_roles(a.fold_csv)
    reserved = pkg.load_reserved(a.reserved)
    bundles = json.loads(a.bundle_sha_json.read_text(encoding="utf-8"))["folds"]
    for fold in FOLDS:
        info = bundles[fold]
        bundle = pkg.verify_bundle_file(REPO / info["file"], info["sha256"], roles,
                                        manifest, reserved, expected=pkg.EXPECTED_COUNTS[fold])
        if bundle["fold"] != fold:
            raise SystemExit("whitelist fold mismatch")


def preflight(a):
    # The builder verifies all 16 source units and any completed fallback folds.
    r = subprocess.run(merge_cmd(a, True), cwd=REPO, text=True, stdout=subprocess.PIPE, check=True)
    status = json.loads(r.stdout)
    found = sum(unit_json(a.out_dir, fold) is not None for fold in FOLDS)
    if status["units_found"] != 16 + found:
        raise SystemExit("unexpected location for a medium LoRA fold")
    a.digest = status["kaggle_sha256"]
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "run", "merge"), default="check")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--existing-root", type=Path, action="append", default=[])
    ap.add_argument("--report-dir", type=Path,
                    default=REPO / "experiments/table_2a_backbones/reports")
    ap.add_argument("--model-id", choices=(DEFAULT_MODEL_ID,), default=DEFAULT_MODEL_ID)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--audio-root", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--fold-csv", type=Path, default=None)
    ap.add_argument("--reserved", type=Path, action="append", default=[])
    ap.add_argument("--bundle-sha-json", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hardware", choices=("r10-L40S-fp16",), default="r10-L40S-fp16")
    a = ap.parse_args(argv)
    validate_args(a)
    if a.mode == "run":
        a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.mode != "merge":
        status = preflight(a)
    if a.mode == "check":
        if a.model_dir and status["pending"]:
            checked_snapshot(a.model_dir)
        cmds = [build_unit_cmd(a, f) for f in FOLDS]
        print(json.dumps({
            "status": "CHECK_ONLY_PASS", "mode": a.mode, "units": status,
            "folds": list(FOLDS), "hardware": a.hardware,
            "model_id": a.model_id, "precision": "fp16",
            "micro_batch": 2, "grad_accum": 8, "effective_batch": 16,
            "eos_deltas": [0, 3, 5], "max_epochs": 10, "patience": 4, "seed": 42,
            "planned_commands": [[str(x) for x in c] for c in cmds],
            "merge_command": [str(x) for x in merge_cmd(a)],
        }, ensure_ascii=False, indent=2))
        return 0
    if a.mode == "run":
        if status["pending"]:
            a.model_dir = resolve_model(a.model_dir)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        for fold in FOLDS:
            if unit_json(a.out_dir, fold) is not None:
                print(f"[table2a-l40s] skip completed {fold}", flush=True)
                continue
            cmd = build_unit_cmd(a, fold)
            print("[table2a-l40s] RUN", fold, a.model_id, flush=True)
            rc = subprocess.call([str(x) for x in cmd], cwd=str(REPO), env=env)
            if rc != 0:
                raise SystemExit(f"unit {fold} failed rc={rc}")
            if unit_json(a.out_dir, fold) is None:
                raise SystemExit(f"unit {fold} finished without JSON")
            preflight(a)
        rc = subprocess.call([str(x) for x in merge_cmd(a)], cwd=str(REPO), env=env)
        raise SystemExit(rc)
    rc = subprocess.call([str(x) for x in merge_cmd(a)], cwd=str(REPO))
    raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
