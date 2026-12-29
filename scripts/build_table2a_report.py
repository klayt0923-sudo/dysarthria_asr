#!/usr/bin/env python3
"""Merge Table 2A per-unit JSONs into the 18/18 2-fold de-identified report.

Existing 16 Kaggle-T4 fp16 unit JSONs are preserved verbatim; optional r10 L40S
fp16 fallback units are merged with explicit per-unit hardware provenance.
"""
import argparse
import hashlib
import math
import tempfile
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
ap.add_argument("--preflight", action="store_true", help="allow only the two pending r10 units")
ap.add_argument("--bundle-sha-json", type=Path)
ap.add_argument("--kaggle-digest")
args = ap.parse_args()
if args.preflight and not args.check_only:
    ap.error("--preflight requires --check-only")
DATA_ROOTS = [Path(x) for x in args.data_root]
OUT = Path(args.report_dir)
# Never replace the checked-in 16-unit snapshot. Keep the custom --report-dir interface.
FROZEN = REPO / "experiments/table_2a_backbones/reports/table2a_kaggle_2fold.json"
target = OUT / FROZEN.name
if (OUT.resolve() == FROZEN.parent.resolve() or
        (target.is_file() and json.loads(target.read_text(encoding="utf-8")).get("units_found") == 16)):
    OUT = OUT / "merged18"

EXPECTED = [
    ("whisper", "openai/whisper-base.en", "zs", "acct1", 74_000_000),
    ("whisper", "openai/whisper-base.en", "lora", "acct1", None),
    ("whisper", "openai/whisper-small.en", "zs", "acct1", 244_000_000),
    ("whisper", "openai/whisper-small.en", "lora", "acct1", None),
    ("whisper", "openai/whisper-medium.en", "zs", "acct1", 769_000_000),
    ("whisper", "openai/whisper-medium.en", "lora", "r10", None),
    ("ctc", "facebook/wav2vec2-base-960h", "ft", "acct2", None),
    ("ctc", "facebook/hubert-base-ls960", "ft", "acct2", None),
    ("ctc", "microsoft/wavlm-base-plus", "ft", "acct2", None),
]
FOLDS = ("fold_05", "fold_08")
DELTAS = ("0.0", "3.0", "5.0")

MEDIUM = ("whisper", "openai/whisper-medium.en", "lora")
EXPECTED_KEYS = {(f, m, mo, fold) for f, m, mo, _, _ in EXPECTED for fold in FOLDS}
MISSING_OK = {(*MEDIUM, f) for f in FOLDS} if args.preflight else set()
bundle_sha = {}
if args.bundle_sha_json:
    bundle_sha = {k: v["sha256"] for k, v in json.loads(
        args.bundle_sha_json.read_text(encoding="utf-8"))["folds"].items()}


def require(ok, reason):
    if not ok:
        raise SystemExit("Table2A: " + reason)


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def validate(d, key):
    family, _, mode, fold = key
    new = key[:3] == MEDIUM
    require(d.get("hardware") == ("r10-L40S-fp16" if new else "Kaggle-T4")
            and d.get("precision") == "fp16" and d.get("seed") == 42, "hardware, precision or seed mismatch")
    sha = d.get("bundle_sha256")
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha)
            and bundle_sha.setdefault(fold, sha) == sha, "whitelist mismatch")
    whisper = family == "whisper"
    require(d.get("decoding_mode") == ("greedy_generate64_eos_bias" if whisper else "greedy_ctc")
            and d.get("ctc_head") in (None, "new_char_head", "pretrained_reused"), "invalid decoder or head")
    for k in ("total_params", "trainable_params", "trainable_pct", "best_step", "final_step",
              "peak_vram_mb", "elapsed_s", "val_loss"):
        require(number(d.get(k)), "invalid " + k)
    for k in ("backbone_lr", "head_lr", "overflow_retries", "nonfinite_forward",
              "fp32_replays", "successful_updates", "examples_used"):
        require(d.get(k) is None or number(d[k]), "invalid " + k)
    require(d.get("ctc_short_words") is None or type(d["ctc_short_words"]) is bool, "invalid CTC flag")
    if mode != "zs":
        require(0 < d["best_step"] <= d["final_step"], "bad checkpoint step")
    if new:
        require((d["total_params"], d["trainable_params"]) == (772507648, 8650752),
                "not the expected medium.en LoRA")
        # Match run_whisper: 731 steps/epoch, evaluate every 365 and at the last step.
        best, last = d["best_step"], d["final_step"]
        require((best % 365 == 0 or best == 7310) and last == min(7310, best + 4 * 365),
                "partial run or nonstandard early stopping")
    metrics = d["metrics_by_delta"]
    require(set(metrics) == (set(DELTAS) if whisper else {"0.0"}), "bad EOS grid")
    for delta, data in metrics.items():
        for cohort in ("patient", "control"):
            c = data[cohort]
            require(c["n_utterances"] == 1020 and c["n_speakers"] == 2, "wrong validation cohort")
            for metric in ("wer", "cer"):
                x = c["macro_speaker_" + metric]
                require(number(x) and d[f"{cohort}_{metric}_delta{int(float(delta))}"] == x,
                        "missing, invalid or inconsistent WER/CER")
        for k in ("S_pp", "D_pp", "I_pp", "exact_acc", "empty_rate", "multi_ins_rate",
                  "ins_any_rate", "repeat_loop_rate"):
            require(number(data["patient"].get(k)), "invalid patient " + k)
    if not whisper:
        require(all(d.get(f"{c}_{m}_delta{k}") is None for c in ("patient", "control")
                    for m in ("wer", "cer") for k in (3, 5)), "spurious CTC sweep")


units, kaggle = {}, {}
inputs = set()
for root in DATA_ROOTS:
    if args.preflight and root == DATA_ROOTS[-1] and not root.exists():
        continue  # The new output directory need not exist in check mode.
    require(root.is_dir(), "missing data directory")
    for p in sorted(root.rglob("table2a_*.json")):
        if p.resolve() in inputs:
            continue
        raw = p.read_bytes()
        d = json.loads(raw)
        if "table_rows" in d and "family" not in d:
            continue  # aggregate reports are not units
        inputs.add(p.resolve())
        key = tuple(d.get(k) for k in ("family", "model_id", "mode", "fold"))
        require(key in EXPECTED_KEYS and key not in units, "unknown or duplicate unit")
        validate(d, key)
        units[key] = d
        if key[:3] != MEDIUM:
            kaggle[key] = hashlib.sha256(raw).digest()
require((EXPECTED_KEYS - units.keys()) <= MISSING_OK, "missing required fold(s)")
digest = hashlib.sha256(b"".join(kaggle[k] for k in sorted(kaggle))).hexdigest()
require(not args.kaggle_digest or args.kaggle_digest == digest, "Kaggle input bytes changed")
if args.preflight:
    print(json.dumps({"status": "PRECHECK_PASS", "units_found": len(units),
                      "pending": 18-len(units), "kaggle_sha256": digest}))
    raise SystemExit(0)


def mean(xs):
    if not xs or all(x is None for x in xs):
        return None
    require(len(xs) == 2 and all(map(number, xs)), "incomplete fold mean")
    return round(statistics.mean(xs), 6)


def em(key, delta, cohort, field):
    if key[0] == "ctc" and delta != "0.0":
        return None
    return mean([units[(*key, f)]["metrics_by_delta"][delta][cohort][field] for f in FOLDS])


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
    "unit_hardware_breakdown": {h: sum(d["hardware"] == h for d in units.values())
                                for h in hardware_values},
    "kaggle_sha256": digest,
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
jtxt = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
for bad in ("/data/", "/home/", "/Users/", "/root/", "/tmp/", "C:\\"):
    if bad in jtxt:
        raise SystemExit("abs path leak JSON: " + bad)
for bad in ('"ref_text"', '"hyp_text"', '"hyp_norm"', '"word_text"'):
    if bad in jtxt:
        raise SystemExit("raw field leak: " + bad)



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
        patient = units[(r["family"], r["model_id"], r["mode"], f)]["metrics_by_delta"]["0.0"]["patient"]
        head = p.get("ctc_head") or "—"
        lr = ("—" if p.get("backbone_lr") is None else f"{p.get('backbone_lr')}/{p.get('head_lr')}")
        L.append("| " + " | ".join([
            r["family"], r["model_id"], r["mode"], f, fm(p.get("val_loss")),
            "/".join(fm(p.get(f"patient_wer_delta{k}")) for k in (0, 3, 5)),
            "/".join(fm(p.get(f"control_wer_delta{k}")) for k in (0, 3, 5)),
            fm(p.get("patient_cer_delta0")),
            f"{fm(patient['S_pp'], 2)}/{fm(patient['D_pp'], 2)}/{fm(patient['I_pp'], 2)}",
            pc(patient['exact_acc']),
            pc(patient['multi_ins_rate']),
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
         "with lr=3e-4 and 10% warmup while the backbone uses lr=3e-5; CNN feature_extractor "
         "is frozen in all CTC runs; native features (no RMS normalization); greedy CTC, "
         "no external LM, no constrained lexicon.")
L.append("- No raw transcripts, audio, or real speaker IDs; aggregates only.")
md = "\n".join(L) + "\n"
for bad in ("/data/", "/home/", "/Users/", "/root/", "/tmp/", "C:\\"):
    if bad in md:
        raise SystemExit("abs path leak MD: " + bad)
if args.check_only:
    print(json.dumps({"status": "CHECK_ONLY_PASS", "units_found": len(units),
                      "units_expected": 18, "pending": len(pending),
                      "hardware": hardware_label,
                      "hardware_breakdown": report["hardware_breakdown"],
                      "unit_hardware_breakdown": report["unit_hardware_breakdown"],
                      "data_roots": len(DATA_ROOTS)}, ensure_ascii=False, indent=2))
    raise SystemExit(0)

OUT.mkdir(parents=True, exist_ok=True)
outputs = {OUT / "table2a_kaggle_2fold.json": jtxt, OUT / "table2a_kaggle_2fold.md": md}
for path in outputs:
    require(not path.is_symlink() and path.resolve() not in inputs
            and path.resolve() not in {FROZEN.resolve(), FROZEN.with_suffix(".md").resolve()},
            "report target aliases an input")
for path, payload in outputs.items():
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT, delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, path)
print("WROTE", len(jtxt), len(md), "units", len(units), "pending", len(pending))
print(md[:2500])
