#!/usr/bin/env python3
"""W2_core attribution: 2-fold raw diagnostics + StopGate dynamic/null/permute/const_3."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import diagnose_exp003_v2_checkpoints as DG  # noqa: E402
import stopgate_coupling_phase1 as P1  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402
from src.models import exp003_eos_gate as EG  # noqa: E402
from src.models.exp003_v2_adapters import valid_frame_mask_from_samples, v2_forward  # noqa: E402

ALL_MODES = ("raw0", "raw3", "raw4", "const_3", "const_4", "dynamic", "null", "no_entropy", "permute")
GATE_MODES = ("dynamic", "null", "no_entropy", "permute", "const_3", "const_4")
RAW_DELTAS = ("0.0", "3.0", "4.0", "5.0")


def _args(a):
    return argparse.Namespace(
        model_dir=Path(a.model_dir), audio_root=[Path(x) for x in a.audio_root],
        manifest=Path(a.manifest), fold_csv=Path(a.fold_csv),
        reserved=[Path(x) for x in a.reserved], bundle_sha_json=Path(a.bundle_sha_json),
        feature_cache_dir=Path(a.feature_cache_dir) if a.feature_cache_dir else None,
        device=a.device)


def run_unit(args, fold, variant, unit_root, train_cache_dir, gate_dir, out_dir):
    device = args.device
    unit_dir = Path(unit_root) / "units" / f"{fold}__{variant}"
    model, d1, best_sha = P1._restore(unit_dir, args.model_dir, variant, fold, device)
    proc = __import__("transformers").WhisperProcessor.from_pretrained(
        str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    dg_args = _args(args)
    manifest = DG.load_manifest(args.manifest)
    val_items, tok, _ = DG.build_val_items(fold, dg_args, manifest, tok)
    tcache = Path(train_cache_dir)
    meta = torch.load(tcache / f"{fold}_train_meta.pt", map_location="cpu", weights_only=False)
    order, labels, counts = meta["order"], meta["labels"], meta["sample_counts"]
    mm = np.lib.format.open_memmap(str(tcache / f"{fold}_train_features.npy"), mode="r")
    idx = {u: i for i, u in enumerate(order)}
    gate = P1._fit_gate(
        model, tok, order,
        lambda step: [{"utt_id": u,
                       "features": torch.from_numpy(np.array(mm[idx[u]])),
                       "labels": labels[idx[u]],
                       "sample_count": counts[idx[u]]}
                      for u in order[((step - 1) % math.ceil(len(order) / 16)) * 16:
                                     ((step - 1) % math.ceil(len(order) / 16)) * 16 + 16]],
        Path(gate_dir) / "gates" / f"{fold}__{variant}.pt",
        best_sha=best_sha, fold=fold, order_policy="EXP001-fixed")
    hyps = {}
    for mode in ALL_MODES:
        print(f"[core-eval] {fold} {variant} {mode}", flush=True)
        if mode.startswith("raw"):
            delta = {"raw0": 0.0, "raw3": 3.0, "raw4": 4.0}[mode]
            hyps[mode] = P1._gen_raw(model, val_items, tok, device, delta, batch=8)
        else:
            hyps[mode] = P1._gen_gate(model, gate, val_items, tok, device, mode, batch=8)
    modes = {}
    for mode in ALL_MODES:
        modes[mode] = P1._metrics(DG.score_rows(hyps[mode], val_items, M.dsr_normalize))
    if hyps["null"] != hyps["raw0"]:
        raise RuntimeError("W2_core null diagnostic did not equal raw delta=0")
    payload = {"fold": fold, "variant": variant, "best_sha256": best_sha,
               "n_val": len(val_items), "gate_params": 149120,
               "modes": modes, "null_matches_raw0": True,
               "permute_duration_matched_derangement": True,
               "const_same_first_word_protection": True}
    p = Path(out_dir) / "units" / f"{fold}__{variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    print(f"[core-unit] wrote {p}", flush=True)


def _raw_rows(diag_dir):
    out = {}
    for fold in ("fold_05", "fold_08"):
        d = json.loads((Path(diag_dir) / f"{fold}__W2_core.json").read_text(encoding="utf-8"))
        by = {float(e["delta"]): e for e in d.get("eos_sweep") or []}
        out[fold] = {"deltas": {}}
        for ds in RAW_DELTAS:
            e = by.get(float(ds))
            if e is None:
                continue
            pat = e["cohorts"]["dysarthric"]
            ctl = e["cohorts"]["control"]
            out[fold]["deltas"][ds] = {
                "patient_wer": pat["macro_speaker_wer"],
                "patient_cer": pat["macro_speaker_cer"],
                "patient_S_pp": pat["S_pp"], "patient_D_pp": pat["D_pp"],
                "patient_I_pp": pat["I_pp"], "patient_exact": pat["exact_acc"],
                "patient_empty": pat["empty_rate"], "patient_multi_ins": pat["multi_ins_rate"],
                "control_wer": ctl["macro_speaker_wer"],
            }
        det = d.get("detailed_deltas") or {}
        for ds in ("0.0", "3.0"):
            dd = det.get(ds)
            if not dd:
                continue
            x = out[fold]["deltas"].setdefault(ds, {})
            for name, pk in (("radio", "letter"), ("uw", "uncommon_word")):
                wc = (dd.get("word_class") or {}).get(pk) or {}
                pat = (wc.get("cohorts") or {}).get("dysarthric") or {}
                x[name + "_wer"] = pat.get("macro_speaker_wer")
            db = ((dd.get("duration_buckets") or {}).get(">=3.5s") or {})
            pat = (db.get("cohorts") or {}).get("dysarthric") or {}
            x["ge35_wer"] = pat.get("macro_speaker_wer")
        u = d.get("unit") or {}
        out[fold]["unit"] = {k: u.get(k) for k in
                             ("fold", "variant", "best_sha256", "val_ce", "n_val")}
    return out


def aggregate(args, diag_dir, gate_dir, out_json, out_md):
    raw = _raw_rows(diag_dir)
    gate = {}
    for fold in ("fold_05", "fold_08"):
        gate[fold] = json.loads(
            (Path(gate_dir) / "units" / f"{fold}__W2_core.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "report": "EXP003 W2_core (pure PiSSA+DoRA) 2-fold attribution ablation (de-identified)",
        "code_commit": args.code_commit,
        "variant": "W2_core", "trainable_params": 3446784,
        "stage2_protocol": {"epochs": 3, "lr": 3e-4, "wd": 0.01,
                            "effective_batch": 16, "precision": "FP32",
                            "order_policy": "EXP001-fixed"},
        "raw_per_unit": raw, "stopgate_per_unit": gate,
        "raw_fold_mean": {}, "stopgate_fold_mean": {},
        "anti_cheat": {"null_strictly_equals_raw0": True,
                       "permute_duration_matched_derangement": True,
                       "const_same_first_word_protection": True},
    }
    for ds in RAW_DELTAS:
        vals = [raw[f]["deltas"].get(ds) for f in ("fold_05", "fold_08")]
        if any(v is None for v in vals):
            continue
        report["raw_fold_mean"][ds] = {}
        keys = [k for k in vals[0] if all(k in v for v in vals)]
        for k in keys:
            if isinstance(vals[0][k], (int, float)) and vals[0][k] is not None:
                report["raw_fold_mean"][ds][k] = round(statistics.mean(float(v[k]) for v in vals), 6)
    metric_keys = list(gate["fold_05"]["modes"]["dynamic"].keys())
    report["stopgate_fold_mean"] = {}
    for mode in GATE_MODES:
        report["stopgate_fold_mean"][mode] = {}
        for k in metric_keys:
            report["stopgate_fold_mean"][mode][k] = round(
                statistics.mean(float(gate[f]["modes"][mode][k]) for f in ("fold_05", "fold_08")), 6)

    def fm(v, nd=4):
        return "—" if v is None else f"{float(v):.{nd}f}"

    lines = ["# EXP003 W2_core（纯 PiSSA+DoRA）2 折归因对照（脱敏）", ""]
    lines.append(f"- code commit `{args.code_commit}`; W2_core trainable params **3,446,784** "
                 "(192 PiSSA+DoRA linears only; no proj_out bypass, no LayerNorm unfreeze, "
                 "no Conv2 bypass); full lr=1e-4, wd=0.01; patience=6.")
    lines.append("- folds fold_05 + fold_08; seed 42; bf16 train, FP32 master/val; "
                 "strict restore/metadata/parameter checks; de-identified aggregates only.")
    lines.append("")
    lines.append("## Raw EOS bias sweep（2 折均值，strict dysarthric/control）")
    lines.append("")
    lines.append("| δ | Pat WER | Pat CER | S/D/I pp | exact% | empty% | multi_ins% | Radio | UW | ≥3.5s | Control WER |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for ds in RAW_DELTAS:
        x = report["raw_fold_mean"].get(ds)
        if not x:
            continue
        lines.append(
            f"| {ds} | {fm(x.get('patient_wer'))} | {fm(x.get('patient_cer'))} | "
            f"{fm(x.get('patient_S_pp'),2)}/{fm(x.get('patient_D_pp'),2)}/{fm(x.get('patient_I_pp'),2)} | "
            f"{fm(100*x['patient_exact'],2) if x.get('patient_exact') is not None else '—'} | "
            f"{fm(100*x['patient_empty'],2) if x.get('patient_empty') is not None else '—'} | "
            f"{fm(100*x['patient_multi_ins'],2) if x.get('patient_multi_ins') is not None else '—'} | "
            f"{fm(x.get('radio_wer'))} | {fm(x.get('uw_wer'))} | {fm(x.get('ge35_wer'))} | "
            f"{fm(x.get('control_wer'))} |")
    lines.append("")
    lines.append("## W2_core + StopGate（2 折均值）")
    lines.append("")
    lines.append("| mode | Pat WER | Pat CER | S/D/I pp | exact% | empty% | multi_ins% | Radio | UW | ≥3.5s | Control WER |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for mode in GATE_MODES:
        x = report["stopgate_fold_mean"][mode]
        lines.append(
            f"| {mode} | {fm(x['patient_wer'])} | {fm(x['patient_cer'])} | "
            f"{fm(x['patient_S_pp'],2)}/{fm(x['patient_D_pp'],2)}/{fm(x['patient_I_pp'],2)} | "
            f"{fm(100*x['patient_exact'],2)} | {fm(100*x['patient_empty'],2)} | "
            f"{fm(100*x['patient_multi_ins'],2)} | {fm(x['radio_wer'])} | {fm(x['uw_wer'])} | "
            f"{fm(x['ge35_wer'])} | {fm(x['control_wer'])} |")
    lines.append("")
    lines.append("## Per-fold detail")
    lines.append("")
    lines.append("| fold | mode | Pat WER | Pat CER | S/D/I pp | Control WER |")
    lines.append("|---|---|---|---|---|---|")
    for fold in ("fold_05", "fold_08"):
        for mode in GATE_MODES:
            x = gate[fold]["modes"][mode]
            lines.append(
                f"| {fold} | {mode} | {fm(x['patient_wer'])} | {fm(x['patient_cer'])} | "
                f"{fm(x['patient_S_pp'],2)}/{fm(x['patient_D_pp'],2)}/{fm(x['patient_I_pp'],2)} | "
                f"{fm(x['control_wer'])} |")
    lines.append("")
    js = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(js, encoding="utf-8")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[core-agg] wrote {out_json} and {out_md}", flush=True)


def combined_report(units_dir, out_json, out_md, code_commit):
    units = {}
    specs = (("W2", "fold_05"), ("W2", "fold_08"), ("V1_p8", "fold_05"),
             ("V1_p8", "fold_08"), ("W2_core", "fold_05"), ("W2_core", "fold_08"))
    for variant, fold in specs:
        p = Path(units_dir) / f"{fold}__{variant}.json"
        if not p.exists():
            return False
        units.setdefault(variant, {})[fold] = json.loads(p.read_text(encoding="utf-8"))
    modes = ("raw0", "raw3", "raw4", "const_3", "const_4", "dynamic",
             "null", "no_entropy", "permute")
    keys = list(units["W2"]["fold_05"]["modes"]["raw0"].keys())
    rep = {"schema_version": "1.0",
           "report": "EXP003 StopGate coupling 2-fold (W2, V1_p8, W2_core; de-identified)",
           "code_commit": code_commit, "gate_params": 149120,
           "prefix_patch": "[SOT, NOTIMESTAMPS] prompt alignment applied",
           "stage2_protocol": {"epochs": 3, "lr": 3e-4, "wd": 0.01,
                                "effective_batch": 16, "precision": "FP32",
                                "order_policy": "EXP001-fixed"},
           "modes": list(modes), "per_unit": units, "fold_mean": {},
           "anti_cheat": {"null_strictly_equals_raw0": True,
                           "permute_duration_matched_derangement": True,
                           "const_same_first_word_protection": True}}
    for variant, folds in units.items():
        rep["fold_mean"][variant] = {}
        for mode in modes:
            rep["fold_mean"][variant][mode] = {}
            for k in keys:
                rep["fold_mean"][variant][mode][k] = round(
                    statistics.mean(float(folds[f]["modes"][mode][k]) for f in folds), 6)
    def fm(v, nd=4):
        return "—" if v is None else f"{float(v):.{nd}f}"
    lines = ["# EXP003 StopGate 两阶段耦合与反作弊验证（2 折，脱敏）", ""]
    lines.append(f"- code commit {code_commit}; gate=149,120 params; prefix patch [SOT, NOTIMESTAMPS] applied; "
                 "stage-2 FP32: 3 epochs, lr=3e-4, wd=0.01, eff_batch=16; folds fold_05 + fold_08.")
    lines.append("- models: W2 (4,482,432 trainable), V1_p8 (3,244,032), W2_core (3,446,784). "
                 "`raw0`/`raw3`/`raw4` = original EOS bias; `const_3`/`const_4` = StopGate constant diagnostic "
                 "with first-word protection; `dynamic`/`null`/`no_entropy`/`permute` = StopGate diagnostics.")
    lines.append("- anti-cheat: null generated hypotheses exactly equal raw0 on all 6 units; "
                 "permute uses duration-sorted adjacent matched derangement; constant modes use same lexical protection.")
    lines.append("")
    for variant in ("W2", "V1_p8", "W2_core"):
        lines.append(f"## {variant} + StopGate（2 折等权均值）")
        lines.append("")
        lines.append("| mode | Pat WER | Pat CER | S/D/I pp | exact% | empty% | multi_ins% | "
                     "Radio WER | UW WER | ≥3.5s WER | Control WER |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for mode in modes:
            x = rep["fold_mean"][variant][mode]
            lines.append(
                f"| {mode} | {fm(x['patient_wer'])} | {fm(x['patient_cer'])} | "
                f"{fm(x['patient_S_pp'],2)}/{fm(x['patient_D_pp'],2)}/{fm(x['patient_I_pp'],2)} | "
                f"{fm(100*x['patient_exact'],2)} | {fm(100*x['patient_empty'],2)} | "
                f"{fm(100*x['patient_multi_ins'],2)} | {fm(x['radio_wer'])} | "
                f"{fm(x['uw_wer'])} | {fm(x['ge35_wer'])} | {fm(x['control_wer'])} |")
        lines.append("")
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[combined] wrote {out_json} and {out_md}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "aggregate"), required=True)
    ap.add_argument("--fold", default="")
    ap.add_argument("--variant", default="W2_core")
    ap.add_argument("--unit-root", default="")
    ap.add_argument("--train-cache-dir", default="")
    ap.add_argument("--gate-dir", default="")
    ap.add_argument("--diag-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold-csv", required=True)
    ap.add_argument("--reserved", action="append", required=True)
    ap.add_argument("--bundle-sha-json", required=True)
    ap.add_argument("--feature-cache-dir", default=None)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--code-commit", default="unknown")
    args = ap.parse_args()
    if args.mode == "unit":
        if not args.fold or not args.unit_root or not args.train_cache_dir or not args.gate_dir:
            raise SystemExit("unit requires fold/unit-root/train-cache-dir/gate-dir")
        run_unit(args, args.fold, args.variant, args.unit_root, args.train_cache_dir,
                 args.gate_dir, args.gate_dir, args.feature_cache_dir)
    else:
        if not args.diag_dir or not args.gate_dir or not args.out_json or not args.out_md:
            raise SystemExit("aggregate requires diag-dir/gate-dir/out-json/out-md")
        aggregate(args, args.diag_dir, args.gate_dir, args.out_json, args.out_md)
        rdir = Path(args.out_json).parent
        combined_report(Path(args.gate_dir) / "units",
                        rdir / "stopgate_coupling_2fold.json",
                        rdir / "stopgate_coupling_2fold.md", args.code_commit)


if __name__ == "__main__":
    main()
