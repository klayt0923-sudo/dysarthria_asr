#!/usr/bin/env python3
"""Relay B: Table 3 W2 component ablations on fold_05 + fold_08 (CPU-checked).

Variants added to exp003_wallbreakers.py:
  W2_no_dora  4,279,680   PiSSA + boundary pathways, no DoRA magnitude
  W2_no_pissa 4,482,432   DoRA + boundary pathways, standard LoRA init
  W2_no_proj  3,640,320   PiSSA+DoRA + Conv2 + All-LN, no proj_out bypass
  W2_no_conv_ln 4,288,896 PiSSA+DoRA + proj_out, no Conv2/All-LN

`--mode train` runs D1 (patience=6) for the 8 fold/variant units and then the
per-unit EOS diagnostics (0,3,4,5; detail 0,3).  `--mode report` merges the new
units with the already frozen V1_p8 / W1 / W2_core / W2 reports into
experiments/exp_003_v2/reports/table3_w2_ablation_2fold.{json,md}.
`--check-only` is CPU-only and never needs audio, weights or GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NEW_VARIANTS = ("W2_no_dora", "W2_no_pissa", "W2_no_proj", "W2_no_conv_ln")
ALL_VARIANTS = ("V1_p8", "W1", "W2_core", "W2") + NEW_VARIANTS
EXPECTED = {"V1_p8": 3244032, "W1": 4279680, "W2": 4482432,
            "W2_core": 3446784, "W2_no_dora": 4279680, "W2_no_pissa": 4482432,
            "W2_no_proj": 3640320, "W2_no_conv_ln": 4288896}
FOLDS = ("fold_05", "fold_08")
DELTAS = ("0.0", "3.0", "4.0", "5.0")


def _run(cmd, env=None, check=True):
    print("[relay-b]", " ".join(str(x) for x in cmd), flush=True)
    return subprocess.run([str(x) for x in cmd], env=env, check=check)


def _check_only():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    from src.models import exp003_wallbreakers as WB
    from src.train import run_exp003_v2_d1 as D1

    cfg = WhisperConfig(vocab_size=51864, d_model=768, encoder_layers=12,
                        decoder_layers=12, encoder_attention_heads=12,
                        decoder_attention_heads=12, encoder_ffn_dim=3072,
                        decoder_ffn_dim=3072, num_mel_bins=80,
                        max_source_positions=1500, max_target_positions=448,
                        pad_token_id=2, eos_token_id=2, bos_token_id=1,
                        decoder_start_token_id=1)
    for v in NEW_VARIANTS:
        with __import__("torch").device("meta"):
            m = WhisperForConditionalGeneration(cfg)
        WB.inject_wallbreaker(m, v, seed=42)
        n = WB.assert_expected_wallbreaker_params(m, v)
        if n != EXPECTED[v]:
            raise AssertionError((v, n, EXPECTED[v]))
        if v not in D1.SUPPORTED_VARIANTS or D1.WB_EXPECTED_TRAINABLE.get(v) != n:
            raise AssertionError(f"D1 wiring missing {v}")
        if D1.patience_for_variant(v, {"early_stopping_patience": 4}) != 6:
            raise AssertionError(f"patience != 6 for {v}")
    print(json.dumps({"status": "CHECK_ONLY_PASS", "variants": {
        v: EXPECTED[v] for v in NEW_VARIANTS}, "folds": list(FOLDS),
        "d1_patience": 6}, ensure_ascii=False, indent=2))


def _train_args(a, fold, variant):
    cmd = [sys.executable, "-u", str(REPO / "src/train/run_exp003_v2_d1.py"), "--resume",
           "--mode", "d1", "--precision", "bf16", "--folds", fold,
           "--variants", variant, "--model-dir", str(a.model_dir),
           "--manifest", str(a.manifest), "--fold-csv", str(a.fold_csv),
           "--bundle-sha-json", str(a.whitelist_manifest),
           "--out-dir", str(a.out_dir), "--device", str(a.device)]
    for r in a.audio_root:
        cmd += ["--audio-root", str(r)]
    for r in a.reserved:
        cmd += ["--reserved", str(r)]
    return cmd


def _diag_args(a, fold, variant):
    return [sys.executable, "-u", str(REPO / "scripts" / "diagnose_exp003_v2_checkpoints.py"),
            "--unit-dir", str(a.out_dir / "units" / f"{fold}__{variant}"),
            "--model-dir", str(a.model_dir), "--manifest", str(a.manifest),
            "--fold-csv", str(a.fold_csv), "--bundle-sha-json", str(a.whitelist_manifest),
            "--feature-cache-dir", str(a.feature_cache_dir),
            "--device", str(a.device), "--gen-batch", "16", "--eos-deltas", "0,3,4,5",
            "--detail-deltas", "0,3",
            "--out-json", str(a.out_dir / "diag" / f"{fold}__{variant}.json"),
            "--out-md", str(a.out_dir / "diag" / f"{fold}__{variant}.md")] + \
           sum((["--audio-root", str(r)] for r in a.audio_root), []) + \
           sum((["--reserved", str(r)] for r in a.reserved), [])


def _verify_pair(out, fold, variant, bundle_sha=None):
    from src.train import run_exp003_v2_d1 as D1
    d = out / "units" / f"{fold}__{variant}"
    train = json.loads((d / "d1_report.json").read_text(encoding="utf-8"))
    diag = json.loads((out / "diag" / f"{fold}__{variant}.json").read_text(encoding="utf-8"))
    unit, restore = diag["unit"], train["restore"]
    if (any((r["fold"], r["variant"]) != (fold, variant) for r in (train, unit))
            or train["params"]["trainable_params"] != EXPECTED[variant]
            or train["seed"] != 42 or train["precision"] != "bf16"
            or train["config_sha256"] != D1.PINNED_CONFIG_SHA256
            or train["base_sha256"] != D1.BASE_MODEL_SHA
            or (bundle_sha is not None and (train["data_slice_sha256"] != bundle_sha
                                             or train["code_sha256"] != D1.code_digest()))
            or train["nonfinite_count"] or train["collapsed"] or unit["n_val"] != 2040
            or restore["best_step"] != restore["loaded_best_step"]
            or not unit["best_sha256"] or restore["best_sha256"] != unit["best_sha256"]):
        raise ValueError(f"mismatched D1/diagnostic: {fold}/{variant}")


def run_training(a):
    from src.train import run_exp003_v2_d1 as D1
    if D1.sha256_file(a.model_dir / "model.safetensors") != D1.BASE_MODEL_SHA:
        raise ValueError("unexpected Whisper base")
    bundles = json.loads(a.whitelist_manifest.read_text(encoding="utf-8"))["folds"]
    for fold in FOLDS:
        for variant in NEW_VARIANTS:
            unit_dir = a.out_dir / "units" / f"{fold}__{variant}"
            if not (unit_dir / "d1_report.json").is_file():
                _run(_train_args(a, fold, variant))
            if not (a.out_dir / "diag" / f"{fold}__{variant}.json").is_file():
                _run(_diag_args(a, fold, variant))
            _verify_pair(a.out_dir, fold, variant, bundles[fold]["sha256"])


def _mean(xs):
    if len(xs) != len(FOLDS) or any(x is None or not math.isfinite(x) for x in xs):
        raise ValueError("expected two finite fold metrics")
    return round(statistics.mean(xs), 6)


def _diag_delta(path, delta):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if sum(float(e["delta"]) == float(delta) for e in d["eos_sweep"]) != 1:
        raise ValueError(f"missing or duplicate delta {delta}: {path}")
    for e in d["eos_sweep"]:
        if abs(float(e["delta"]) - float(delta)) < 1e-9:
            pat = (e.get("cohorts") or {}).get("dysarthric") or {}
            ctl = (e.get("cohorts") or {}).get("control") or {}
            return {"patient_macro_wer": pat.get("macro_speaker_wer"),
                    "patient_macro_cer": pat.get("macro_speaker_cer"),
                    "control_macro_wer": ctl.get("macro_speaker_wer"),
                    "control_macro_cer": ctl.get("macro_speaker_cer")}
    return None


def _baseline_rows(report_dir):
    rows = {}
    w = json.loads((report_dir / "wallbreakers_2fold.json").read_text(encoding="utf-8"))
    for v in ("W1", "W2"):
        rows[v] = {"trainable": EXPECTED[v], "source": "wallbreakers_2fold.json", "delta": {}}
        for ds in DELTAS:
            r = (w.get("tables_by_delta") or {}).get(ds, {}).get(v)
            if r:
                rows[v]["delta"][ds] = {k: r.get(k) for k in (
                    "patient_macro_wer", "patient_macro_cer",
                    "control_macro_wer", "control_macro_cer")}
    loc = json.loads((report_dir / "localization_surgery.json").read_text(encoding="utf-8"))
    rows["V1_p8"] = {"trainable": EXPECTED["V1_p8"], "source": "localization_surgery.json", "delta": {}}
    for ds in DELTAS:
        r = (loc.get("tables_by_delta") or {}).get(ds, {}).get("V1_p8")
        if r:
            rows["V1_p8"]["delta"][ds] = {k: r.get(k) for k in (
                "patient_macro_wer", "patient_macro_cer",
                "control_macro_wer", "control_macro_cer")}
    core = json.loads((report_dir / "w2_core_ablation_2fold.json").read_text(encoding="utf-8"))
    rows["W2_core"] = {"trainable": EXPECTED["W2_core"],
                       "source": "w2_core_ablation_2fold.json", "delta": {}}
    for ds in DELTAS:
        r = (core.get("raw_fold_mean") or {}).get(ds)
        if r:
            rows["W2_core"]["delta"][ds] = {
                "patient_macro_wer": r.get("patient_wer"),
                "patient_macro_cer": r.get("patient_cer"),
                "control_macro_wer": r.get("control_wer"),
                "control_macro_cer": r.get("control_cer")}
    return rows


def build_report(out_dir, report_dir):
    new_rows = {}
    for v in NEW_VARIANTS:
        new_rows[v] = {"trainable": EXPECTED[v], "source": "new_diag", "delta": {},
                       "per_fold": {}}
        for fold in FOLDS:
            p = out_dir / "diag" / f"{fold}__{v}.json"
            if not p.is_file():
                raise FileNotFoundError(p)
            new_rows[v]["per_fold"][fold] = {}
            for ds in DELTAS:
                e = _diag_delta(p, ds)
                new_rows[v]["per_fold"][fold][ds] = e
        for ds in DELTAS:
            vals = [new_rows[v]["per_fold"][f][ds] for f in FOLDS]
            if all(x is not None for x in vals):
                new_rows[v]["delta"][ds] = {
                    k: _mean([x[k] for x in vals])
                    for k in ("patient_macro_wer", "patient_macro_cer",
                              "control_macro_wer", "control_macro_cer")}
    rows = _baseline_rows(REPO / "experiments/exp_003_v2/reports")
    rows.update(new_rows)
    report = {
        "schema_version": "1.0",
        "report": "Table 3 W2 component ablation (fold_05 + fold_08, de-identified)",
        "protocol": {"folds": list(FOLDS), "seed": 42, "precision": "r10 L40S bf16",
                     "patience_by_variant": {v: 8 if v == "V1_p8" else 6 for v in ALL_VARIANTS},
                     "base_variants": ["V1_p8", "W1", "W2_core", "W2"],
                     "new_variants": list(NEW_VARIANTS),
                     "note": "one-component-at-a-time W2 ablations; delta=3/4/5 are sensitivity columns"},
        "trainable_params": {v: EXPECTED[v] for v in ALL_VARIANTS},
        "variants": rows,
        "delta_columns": list(DELTAS),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    jp = report_dir / "table3_w2_ablation_2fold.json"
    mp = report_dir / "table3_w2_ablation_2fold.md"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    L = ["# Table 3 W2 component ablation (2-fold, de-identified)\n",
         "\n- folds: fold_05 + fold_08; seed=42; r10 L40S bf16; patience=6 (V1_p8=8).",
         "\n- one-component-at-a-time ablation around W2; EOS delta=0/3 sensitivity columns.\n",
         "| variant | trainable | delta0 Patient WER/CER | delta0 Control WER/CER | delta3 Patient WER/CER | delta3 Control WER/CER |",
         "|---|---|---|---|---|---|"]
    for v in ALL_VARIANTS:
        r = rows[v]
        def cell(ds, cohort, metric):
            x = (r["delta"].get(ds) or {})
            return x.get(f"{cohort}_macro_{metric}")
        def pair(ds, cohort):
            w, c = cell(ds, cohort, "wer"), cell(ds, cohort, "cer")
            return "/".join("—" if x is None else f"{x:.6f}" for x in (w, c))
        L.append(f"| {v} | {r['trainable']} | {pair('0.0','patient')} | "
                 f"{pair('0.0','control')} | {pair('3.0','patient')} | "
                 f"{pair('3.0','control')} |")
    mp.write_text("\n".join(L) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["all", "train", "report"], default="all")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--report-dir", type=Path,
                    default=REPO / "experiments/exp_003_v2/reports")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--audio-root", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path,
                    default=REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz")
    ap.add_argument("--fold-csv", type=Path,
                    default=REPO / "experiments/exp_001_baseline/loso_15fold.csv")
    ap.add_argument("--reserved", type=Path, action="append", default=[])
    ap.add_argument("--whitelist-manifest", type=Path, default=None)
    ap.add_argument("--feature-cache-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if a.check_only:
        _check_only()
        return 0
    if a.mode in ("all", "train"):
        if a.out_dir is None or a.model_dir is None or a.whitelist_manifest is None:
            raise SystemExit("train needs --out-dir/--model-dir/--whitelist-manifest")
        if not a.audio_root:
            raise SystemExit("train needs --audio-root")
        if not a.reserved:
            a.reserved = [REPO / "experiments/exp_001_baseline/block2_split.csv"]
        if a.feature_cache_dir is None:
            a.feature_cache_dir = a.out_dir / "feature_cache"
        a.out_dir.mkdir(parents=True, exist_ok=True)
        (a.out_dir / "diag").mkdir(exist_ok=True)
        run_training(a)
    if a.mode in ("all", "report"):
        if a.out_dir is None:
            raise SystemExit("report needs --out-dir")
        if a.mode == "report":
            for fold in FOLDS:
                for variant in NEW_VARIANTS:
                    _verify_pair(a.out_dir, fold, variant)
        r = build_report(a.out_dir, a.report_dir)
        print(f"[relay-b] report variants={len(r['variants'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
