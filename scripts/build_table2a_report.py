#!/usr/bin/env python3
"""Merge Table 2A per-unit JSONs into the 18/18 2-fold de-identified report.

Existing 16 Kaggle-T4 fp16 unit JSONs are preserved verbatim; optional r10 L40S
fp16 fallback units are merged with explicit per-unit hardware provenance.
"""
import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data-root", type=Path, action="append", required=True)
ap.add_argument("--report-dir", type=Path,
                default=REPO / "experiments/table_2a_backbones/reports")
ap.add_argument("--check-only", action="store_true")
args = ap.parse_args()
DATA_ROOTS = [Path(x) for x in args.data_root]
OUT = Path(args.report_dir)
if not args.check_only:
    OUT.mkdir(parents=True, exist_ok=True)

EXPECTED = [
    ("whisper", "openai/whisper-base.en", "zs", "acct1", 74_000_000),
    ("whisper", "openai/whisper-base.en", "lora", "acct1", None),
    ("whisper", "openai/whisper-small.en", "zs", "acct1", 244_000_000),
    ("whisper", "openai/whisper-small.en", "lora", "acct1", None),
    ("whisper", "openai/whisper-medium.en", "zs", "acct1", 769_000_000),
    ("whisper", "openai/whisper-medium.en", "lora", "acct1", None),
    ("ctc", "facebook/wav2vec2-base-960h", "ft", "acct2", None),
    ("ctc", "facebook/hubert-base-ls960", "ft", "acct2", None),
    ("ctc", "microsoft/wavlm-base-plus", "ft", "acct2", None),
]
FOLDS = ("fold_05", "fold_08")
DELTAS = ("0.0", "3.0", "5.0")

units = {}
files = []
for root in DATA_ROOTS:
    files += sorted(root.rglob("table2a_*.json"))
for p in files:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not all(k in d for k in ("family", "model_id", "mode", "fold")):
        continue
    key = (d["family"], d["model_id"], d["mode"], d["fold"])
    if key in units:
        raise SystemExit(f"duplicate Table2A unit: {key}")
    units[key] = d


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 6) if xs else None


def mget(d, path, default=None):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur


def em(key, delta, cohort, field):
    hrs = []
    for f in FOLDS:
        u = units.get((key[0], key[1], key[2], f))
        if not u:
            continue
        e = (u.get("metrics_by_delta") or {}).get(delta)
        if not e:
            continue
        hrs.append((e.get(cohort) or {}).get(field))
    return mean(hrs)


def row_for(family, model_id, mode, acct):
    key = (family, model_id, mode)
    us = [units.get((family, model_id, mode, f)) for f in FOLDS]
    present = [u for u in us if u]
    first = present[0] if present else {}
    r = {
        "family": family, "model_id": model_id, "mode": mode, "acct": acct,
        "hardware": first.get("hardware") or "Kaggle-T4",
        "precision": first.get("precision") or "fp16",
        "decoding_mode": first.get("decoding_mode"),
        "n_folds_present": len(present),
        "total_params": first.get("total_params"),
        "trainable_params": first.get("trainable_params"),
        "trainable_pct": first.get("trainable_pct"),
        "val_loss_mean": mean([u.get("val_loss") for u in present]),
        "peak_vram_mb_max": max([u.get("peak_vram_mb") or 0 for u in present]) if present else None,
        "elapsed_s_mean": mean([u.get("elapsed_s") for u in present]),
        "best_step_per_fold": {f: (units.get((family, model_id, mode, f)) or {}).get("best_step")
                               for f in FOLDS},
        "per_fold": {f: {k: (units.get((family, model_id, mode, f)) or {}).get(k) for k in
                         ("val_loss", "patient_wer_delta0", "patient_wer_delta3",
                          "patient_wer_delta5", "control_wer_delta0", "control_wer_delta3",
                          "control_wer_delta5", "patient_cer_delta0", "patient_cer_delta3",
                          "patient_cer_delta5", "control_cer_delta0", "control_cer_delta3",
                          "control_cer_delta5", "best_step", "final_step",
                          "peak_vram_mb", "elapsed_s", "total_params",
                          "trainable_params", "trainable_pct", "decoding_mode",
                          "ctc_head", "backbone_lr", "head_lr", "ctc_short_words",
                          "overflow_retries", "nonfinite_forward", "fp32_replays",
                          "successful_updates", "examples_used")}
                       for f in FOLDS},
    }
    for d in DELTAS:
        ds = d
        r[f"patient_wer_delta{int(float(d))}"] = em(key, ds, "patient", "macro_speaker_wer")
        r[f"control_wer_delta{int(float(d))}"] = em(key, ds, "control", "macro_speaker_wer")
        r[f"patient_cer_delta{int(float(d))}"] = em(key, ds, "patient", "macro_speaker_cer")
        r[f"control_cer_delta{int(float(d))}"] = em(key, ds, "control", "macro_speaker_cer")
        r[f"patient_S_pp_delta{int(float(d))}"] = em(key, ds, "patient", "S_pp")
        r[f"patient_D_pp_delta{int(float(d))}"] = em(key, ds, "patient", "D_pp")
        r[f"patient_I_pp_delta{int(float(d))}"] = em(key, ds, "patient", "I_pp")
        r[f"patient_exact_delta{int(float(d))}"] = em(key, ds, "patient", "exact_acc")
        r[f"patient_empty_delta{int(float(d))}"] = em(key, ds, "patient", "empty_rate")
        r[f"patient_multi_ins_delta{int(float(d))}"] = em(key, ds, "patient", "multi_ins_rate")
        r[f"patient_ins_any_delta{int(float(d))}"] = em(key, ds, "patient", "ins_any_rate")
        r[f"patient_repeat_delta{int(float(d))}"] = em(key, ds, "patient", "repeat_loop_rate")
    return r


table_rows = [row_for(f, m, mo, a) for f, m, mo, a, _ in EXPECTED]
pending = []
for f, m, mo, a, _ in EXPECTED:
    for fold in FOLDS:
        if (f, m, mo, fold) not in units:
            pending.append({"family": f, "model_id": m, "mode": mo, "fold": fold,
                            "acct": a, "status": "missing_or_pending"})

ref = {
    "note": ("Table 3 strongest 3-5M trainable PEFT anchors on r10 L40S bf16, not "
             "pooled with Kaggle-T4 fp16; 2-fold patient macro WER"),
    "X2_F1": {"trainable_params": 3282432, "patient_wer_delta0": 0.540698,
              "patient_wer_delta3": 0.509205, "source": "r10 L40S bf16"},
    "S8_C12": {"trainable_params": 3391488, "patient_wer_delta5": 0.501938,
               "source": "r10 L40S bf16"},
}
hardware_values = sorted({r["hardware"] for r in table_rows if r["n_folds_present"]})
hardware_label = hardware_values[0] if len(hardware_values) == 1 else "mixed: " + " + ".join(hardware_values)
report = {
    "schema_version": "1.0",
    "report": "Table 2A — 2-fold backbone baselines (fp16, de-identified aggregates)",
    "hardware": hardware_label,
    "hardware_breakdown": {h: sum(1 for r in table_rows if r["n_folds_present"] and r["hardware"] == h)
                           for h in hardware_values},
    "precision": "fp16",
    "data_protocol": {"folds": list(FOLDS), "train": 11695, "val": 2040,
                      "test": 0, "block2": 0,
                      "normalization": "dsr-norm-v1.1", "seed": 42},
    "whisper_recipe": "V1-LoRA r=8 alpha=16 dropout=0 lr=1e-4 wd=0.01; ZS unchanged; "
                      "greedy generate(64); EOS delta {0,3,5}; fp32 val/selection",
    "ctc_recipe": "freeze CNN feature_extractor; finetune Transformer + CTC head; "
                  "wav2vec2-base-960h reuse CTC head (head_lr 1e-4) with neutral zero "
                  "masked_spec_embed and SpecAugment disabled; hubert/wavlm new 32-token char head "
                  "with --ctc-short-words (head_lr 3e-4, backbone lr 3e-5, SpecAugment/LayerDrop off, "
                  "micro 4 / grad_accum 4, 10 epochs, patience 4, seed 42, eos_deltas 0; "
                  "wavlm adds gradient checkpointing + expandable_segments to fit T4); "
                  "fp16 with FP32 replay on CTC failures; dynamic padding; greedy CTC; "
                  "no external LM/lexicon; native 16k features (no RMS normalization)",
    "units_found": len(units),
    "units_expected": 18,
    "pending_units": pending,
    "table_rows": table_rows,
    "reference_3_5M_peft_r10_bf16": ref,
}
jtxt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
if args.check_only:
    print(json.dumps({"status": "CHECK_ONLY_PASS", "units_found": len(units),
                      "units_expected": 18, "pending": len(pending),
                      "hardware": hardware_label,
                      "hardware_breakdown": report["hardware_breakdown"],
                      "data_roots": len(DATA_ROOTS)}, ensure_ascii=False, indent=2))
    raise SystemExit(0)
for bad in ("/data/", "/home/", "/Users/", "/root/", "/tmp/", "C:\\"):
    if bad in jtxt:
        raise SystemExit("abs path leak JSON: " + bad)
for bad in ('"ref_text"', '"hyp_text"', '"hyp_norm"', '"word_text"'):
    if bad in jtxt:
        raise SystemExit("raw field leak: " + bad)
(OUT / "table2a_kaggle_2fold.json").write_text(jtxt, encoding="utf-8")


def fm(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"
def pc(x):
    return "—" if x is None else f"{100*x:.2f}"

L = []
L.append("# Table 2A — 2-fold Backbone Baselines (fp16, de-identified)\n")
L.append(f"- hardware: **{hardware_label}**; precision=**fp16**; 16 existing units are Kaggle-T4 fp16" +
         (" and the two fallback units are r10-L40S fp16 (explicitly marked; no bf16 results used)." if "r10-L40S" in hardware_label else ".") + "\n")
L.append("- folds: fold_05 + fold_08; 11,695 train / 2,040 val; test=0, Block-2=0; "
         "same normalization and WER/CER scoring as EXP003; seed=42.\n")
L.append(f"- units found: {len(units)}/18; pending: {len(pending)}\n")
L.append("## Main table (2-fold means)\n")
L.append("| family | model_id | mode | params | trainable | % | val_loss | "
         "Patient WER δ0/δ3/δ5 | Control WER δ0/δ3/δ5 | Patient CER δ0/δ3/δ5 | "
         "Patient S/D/I δ0 pp | Patient exact% δ0 | empty% δ0 | multi_ins% δ0 | "
         "peak MB | elapsed s | best_step (f05/f08) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in table_rows:
    if r["n_folds_present"] == 0:
        continue
    L.append("| " + " | ".join([
        r["family"], r["model_id"], r["mode"],
        str(r["total_params"]), str(r["trainable_params"]),
        ("—" if r["trainable_pct"] is None else f"{r['trainable_pct']:.3f}"),
        fm(r["val_loss_mean"]),
        "/".join(fm(r.get(f"patient_wer_delta{k}"), 4) for k in (0, 3, 5)),
        "/".join(fm(r.get(f"control_wer_delta{k}"), 4) for k in (0, 3, 5)),
        "/".join(fm(r.get(f"patient_cer_delta{k}"), 4) for k in (0, 3, 5)),
        f"{fm(r.get('patient_S_pp_delta0'), 2)}/{fm(r.get('patient_D_pp_delta0'), 2)}/{fm(r.get('patient_I_pp_delta0'), 2)}",
        pc(r.get("patient_exact_delta0")), pc(r.get("patient_empty_delta0")),
        pc(r.get("patient_multi_ins_delta0")),
        ("—" if r["peak_vram_mb_max"] is None else f"{r['peak_vram_mb_max']:.0f}"),
        fm(r["elapsed_s_mean"], 1),
        f"{r['best_step_per_fold'].get('fold_05')}/{r['best_step_per_fold'].get('fold_08')}"]) + " |")
L.append("")
L.append("## Per-fold detail\n")
L.append("| family | model_id | mode | fold | val_loss | Patient WER δ0/δ3/δ5 | Control WER δ0/δ3/δ5 | Patient CER δ0 | S/D/I pp δ0 | exact% δ0 | multi_ins% δ0 | best_step | final_step | head/lr |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in table_rows:
    for f in FOLDS:
        p = (r["per_fold"] or {}).get(f) or {}
        if p.get("val_loss") is None and p.get("patient_wer_delta0") is None:
            continue
        head = p.get("ctc_head") or "—"
        lr = ("—" if p.get("backbone_lr") is None else f"{p.get('backbone_lr')}/{p.get('head_lr')}")
        L.append("| " + " | ".join([
            r["family"], r["model_id"], r["mode"], f, fm(p.get("val_loss")),
            "/".join(fm(p.get(f"patient_wer_delta{k}")) for k in (0, 3, 5)),
            "/".join(fm(p.get(f"control_wer_delta{k}")) for k in (0, 3, 5)),
            fm(p.get("patient_cer_delta0")),
            f"{fm(em((r['family'], r['model_id'], r['mode']), '0.0', 'patient', 'S_pp'), 2)}/{fm(em((r['family'], r['model_id'], r['mode']), '0.0', 'patient', 'D_pp'), 2)}/{fm(em((r['family'], r['model_id'], r['mode']), '0.0', 'patient', 'I_pp'), 2)}",
            pc(em((r['family'], r['model_id'], r['mode']), '0.0', 'patient', 'exact_acc')),
            pc(em((r['family'], r['model_id'], r['mode']), '0.0', 'patient', 'multi_ins_rate')),
            str(p.get("best_step")), str(p.get("final_step")), f"{head} {lr}"]) + " |")
L.append("")
L.append("## Reference: strongest 3–5M PEFT anchors (r10 L40S bf16, not pooled)\n")
L.append("| variant | trainable params | patient WER δ0 | δ3 | δ5 | source |")
L.append("|---|---|---|---|---|---|")
L.append("| X2_F1 | 3,282,432 | 0.540698 | 0.509205 | — | r10 L40S bf16 |")
L.append("| S8_C12 | 3,391,488 | — | — | 0.501938 | r10 L40S bf16 |")
L.append("")
if pending:
    L.append("## Pending units\n")
    for p in pending:
        L.append(f"- {p['acct']} {p['family']} `{p['model_id']}` {p['mode']} {p['fold']}")
    L.append("")
L.append("## Notes\n")
L.append("- Kaggle account limit: max 2 concurrent GPU sessions/account; pending models are "
         "submitted automatically when a slot frees; per-unit outputs are written atomically.")
L.append("- `wav2vec2-base-960h` reuses the pretrained English CTC head; `hubert-base-ls960` "
         "and `wavlm-base-plus` use a newly initialized 32-token character CTC head trained "
         "with lr=1e-4 and 10% warmup while the backbone uses lr=3e-5; CNN feature_extractor "
         "is frozen in all CTC runs; native features (no RMS normalization); greedy CTC, "
         "no external LM, no constrained lexicon.")
L.append("- No raw transcripts, audio, or real speaker IDs; aggregates only.")
md = "\n".join(L) + "\n"
for bad in ("/data/", "/home/", "/Users/", "/root/", "/tmp/", "C:\\"):
    if bad in md:
        raise SystemExit("abs path leak MD: " + bad)
(OUT / "table2a_kaggle_2fold.md").write_text(md, encoding="utf-8")
print("WROTE", len(jtxt), len(md), "units", len(units), "pending", len(pending))
print(md[:2500])
