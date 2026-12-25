#!/usr/bin/env python3
"""EXP003 v2.0.1 pure FP32 evaluation of a saved best.pt (fold whitelist only).

Zero retraining: loads the strict adapter state from best.pt, runs the full fold
validation (FP32 CE + generate(64) + routing/gate telemetry), and for M3 also the
A/B/C/D gate interventions.  Reuses D1.finalize_and_write_report so collapse is
recorded as collapsed=true + collapse_flags and d1_report.json is always written.
No raw hypothesis text is ever written to the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402

import package_dataset_v2 as PKG  # noqa: E402
from src.models.exp003_v2_adapters import v2_load_state_dict  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402
from src.train import run_exp003_v2_d1 as D1  # noqa: E402
from src.train.engine_v2 import file_sha256  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--fold", default="fold_05")
    ap.add_argument("--best-pt", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold-csv", required=True)
    ap.add_argument("--reserved", action="append", required=True)
    ap.add_argument("--bundle-sha-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-precision", default="fp32")
    args = ap.parse_args(argv)
    t0 = time.time()
    if str(args.eval_precision) != "fp32":
        raise SystemExit("pure evaluation must run in FP32")
    cfg, cfg_sha = D1.load_pinned_config(None)
    manifest = PKG.load_manifest(args.manifest)
    fold_roles, _ = PKG.load_fold_roles(args.fold_csv)
    reserved = PKG.load_reserved(args.reserved)
    bundles = json.loads(Path(args.bundle_sha_json).read_text(encoding="utf-8"))
    info = bundles["folds"][args.fold]
    bundle = PKG.verify_bundle_file(info["file"], info["sha256"], fold_roles, manifest,
                                    reserved, expected=D1.WHITELIST_EXPECTED[args.fold])
    base_file = Path(args.model_dir) / "model.safetensors"
    if base_file.exists() and file_sha256(base_file) != D1.BASE_MODEL_SHA:
        raise SystemExit("base model.safetensors sha mismatch")

    import soundfile as sf
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    from src.train.run_loso_exp001 import build_labels
    from transformers import WhisperProcessor

    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    roots = [str(r) for r in args.audio_root]
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    audio_index = build_audio_index(roots, anon)

    def _audio_path(u):
        rec = manifest[u]
        return audio_index[(rec["spk_anon"], rec["block"], rec["prompt_id"])]

    @lru_cache(maxsize=256)
    def base_feats(u):
        x, sr = sf.read(str(_audio_path(u)), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    @lru_cache(maxsize=4096)
    def base_samples(u):
        return int(sf.info(str(_audio_path(u))).frames)

    checks = {"prechecked": 0, "rejected": 0}
    view = D1.AuditedAudioView(bundle, manifest, fold_roles, args.fold, reserved,
                               base_feats, base_samples, checks=checks)
    rows_by_id = {r["utt_id"]: r for r in bundle["rows"]}
    val_ids = sorted(r["utt_id"] for r in bundle["rows"] if r["role"] == "val")
    if len(val_ids) != D1.WHITELIST_EXPECTED[args.fold]["val"]:
        raise SystemExit("val whitelist count drift")
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    def labels_fn(u):
        return list(build_labels(tok, manifest[u].get("word") or "", eot))

    val_items = []
    for uid in val_ids:
        row = rows_by_id[uid]
        val_items.append({
            "utt_id": uid, "speaker": row["spk_anon"],
            "severity": row.get("severity_band", ""), "cohort": row.get("cohort", ""),
            "features": view.features(uid), "labels": labels_fn(uid),
            "sample_count": view.sample_count(uid),
            "ref_text": manifest[uid].get("word") or ""})

    D1.init_rng(D1.SEED)
    model = D1.build_unit_model(args.model_dir, args.variant, seed=D1.SEED,
                                device=args.device)
    payload = torch.load(args.best_pt, map_location="cpu", weights_only=False)
    saved_meta = payload.get("meta")
    if not isinstance(saved_meta, dict):
        raise SystemExit("best.pt has no metadata")
    if (str(saved_meta.get("variant")) != str(args.variant)
            or str(saved_meta.get("fold")) != str(args.fold)
            or int(saved_meta.get("seed", -1)) != int(D1.SEED)
            or str(saved_meta.get("config_sha256")) != cfg_sha
            or str(saved_meta.get("base_sha256")) != D1.BASE_MODEL_SHA
            or str(saved_meta.get("precision")) not in ("fp16", "bf16", "fp32")):
        raise SystemExit(f"best.pt metadata mismatch: {saved_meta}")
    v2_load_state_dict(model, payload["model"], strict=True, meta=saved_meta,
                       expected_meta=saved_meta)
    state = payload.get("state") or {}
    best_sha = file_sha256(args.best_pt)
    base_report = {
        "experiment": "EXP003", "version": "v2.0.1", "mode": "eval_best_fp32",
        "unit_id": f"{args.fold}|{args.variant}", "fold": args.fold,
        "variant": args.variant, "seed": int(D1.SEED),
        "precision": "fp32", "validation_precision": "fp32",
        "master_weights": "fp32", "max_new_tokens": V2.LOCKED_MAX_NEW_TOKENS,
        "selection_metric": "val_ce_loss",
        "weights": {"best_pt": str(args.best_pt), "sha256": best_sha,
                    "meta": saved_meta, "n_state_keys": len(payload["model"])},
        "steps": {"best_step": state.get("best_step"),
                  "final_step": state.get("successful_steps"),
                  "successful_steps": state.get("successful_steps"),
                  "attempted_steps": state.get("attempted_steps"),
                  "overflow_skips": state.get("overflow_skips"),
                  "best_val_loss": state.get("best_val_loss")},
        "restore": {"best_step": state.get("best_step"),
                    "loaded_best_step": state.get("best_step"),
                    "final_step": state.get("successful_steps"),
                    "best_sha256": best_sha},
        "config_sha256": cfg_sha, "base_sha256": D1.BASE_MODEL_SHA,
        "data_slice_sha256": bundle.get("_bundle_sha256"),
        "code_sha256": D1.code_digest(),
        "whitelist_checks": checks,
        "eval_elapsed_seconds": round(time.time() - t0, 2),
    }
    report, report_path = D1.finalize_and_write_report(
        model, args.variant, val_items, tok, args.device, args.out_dir, base_report)
    val = report.get("val", {})
    summary = {"variant": args.variant, "fold": args.fold,
               "report": str(report_path), "collapsed": report.get("collapsed"),
               "collapse_flags": report.get("collapse_flags"),
               "val_ce": val.get("val_ce_loss"),
               "patient_macro_wer": val.get("val_patient_macro_wer"),
               "control_macro_wer": val.get("val_control_macro_wer"),
               "per_severity_wer": {k: v.get("macro_wer")
                                    for k, v in (val.get("per_severity_wer") or {}).items()},
               "n_utterances": val.get("n_utterances"),
               "interventions": {k: {"val_ce": v.get("val_ce_loss"),
                                     "patient": v.get("val_patient_macro_wer"),
                                     "control": v.get("val_control_macro_wer")}
                                 for k, v in (report.get("interventions") or {}).items()},
               "whitelist_checks": checks,
               "elapsed_seconds": round(time.time() - t0, 2),
               "nonfinite_count": report.get("nonfinite_count")}
    print("[eval_best] " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
