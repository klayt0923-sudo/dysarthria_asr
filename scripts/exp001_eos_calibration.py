#!/usr/bin/env python3
"""EXP001 B2/B3 15-fold FP32 EOS calibration (de-identified aggregates only).

Strictly reuses the original EXP001 fold-05-independent 15-fold LOSO validation
manifest (the 11,436 dysarthric validation rows recorded in
``predictions_seed42.jsonl.gz``; no raw transcripts are read into outputs) and the
existing per-fold EXP001 best.pt checkpoints.  Inference is pure FP32 with
generate(max_new_tokens=64, num_beams=1, do_sample=False) and an EOS-token bias
delta in {0,3,4,5}; no external LM, no closed lexicon.  Every output row is an
aggregate; no raw text, audio, or real speaker ID is written.

If any of the 30 best.pt files is missing the script writes a report with the
missing list and exits 0 (never aborts the loc-surgery suite).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def align_counts(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0, 0, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            v = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            d = prev[j] + 1
            ins = row[j - 1] + 1
            row[j] = v if (v <= d and v <= ins) else (d if d <= ins else ins)
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
                0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, D, I


def char_edits(a, b):
    a = a.replace(" ", "")
    b = b.replace(" ", "")
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]


def has_repeat3(words):
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    return False


class EOSBias:
    def __init__(self, eos_id, delta):
        self.eos = int(eos_id)
        self.delta = float(delta)

    def __call__(self, input_ids, scores):
        if self.delta == 0.0:
            return scores
        out = scores.clone()
        out[..., self.eos] = out[..., self.eos] + self.delta
        return out


def _basic(rows):
    n = len(rows)
    if not n:
        return {"n_utterances": 0, "n_speakers": 0}
    by_spk = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
    for r in rows:
        b = by_spk[r["spk"]]
        b[0] += r["word_edits"]
        b[1] += r["ref_words"]
        b[2] += r["char_edits"]
        b[3] += r["ref_chars"]
        b[4] += r["S"]
        b[5] += r["D"]
        b[6] += r["I"]
    wer = {k: v[0] / max(1, v[1]) for k, v in by_spk.items()}
    cer = {k: v[2] / max(1, v[3]) for k, v in by_spk.items()}
    rw = sum(r["ref_words"] for r in rows)
    rc = sum(r["ref_chars"] for r in rows)
    S = sum(r["S"] for r in rows)
    D = sum(r["D"] for r in rows)
    I = sum(r["I"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    return {
        "n_utterances": n, "n_speakers": len(by_spk), "ref_words": rw,
        "ref_chars": rc, "S": S, "D": D, "I": I,
        "S_pp": round(100.0 * S / max(1, rw), 4),
        "D_pp": round(100.0 * D / max(1, rw), 4),
        "I_pp": round(100.0 * I / max(1, rw), 4),
        "wer_pooled": round((S + D + I) / max(1, rw), 6),
        "cer_pooled": round(ce / max(1, rc), 6),
        "macro_speaker_wer": round(sum(wer.values()) / len(wer), 6) if wer else None,
        "macro_speaker_cer": round(sum(cer.values()) / len(cer), 6) if cer else None,
        "exact_acc": round(sum(1 for r in rows if r["exact"]) / n, 6),
        "empty_rate": round(sum(1 for r in rows if r["empty"]) / n, 6),
        "ins_any_rate": round(sum(1 for r in rows if r["ins_any"]) / n, 6),
        "multi_ins_rate": round(sum(1 for r in rows if r["multi_ins"]) / n, 6),
        "repeat_loop_rate": round(sum(1 for r in rows if r["repeat3"]) / n, 6),
    }


def score_fold(items, hyps, M):
    rows = []
    for it in items:
        ref_n = M.dsr_normalize(it["word"])
        hyp_n = M.dsr_normalize(hyps.get(it["utt_id"], ""))
        ref, hyp = ref_n.split(), hyp_n.split()
        S, D, I = align_counts(ref, hyp)
        rows.append({
            "spk": it["spk_anon"], "cohort": it["cohort"],
            "ref_words": len(ref), "ref_chars": len(ref_n.replace(" ", "")),
            "word_edits": S + D + I, "char_edits": char_edits(ref_n, hyp_n),
            "S": S, "D": D, "I": I, "exact": (S + D + I) == 0,
            "empty": len(hyp) == 0, "ins_any": I >= 1, "multi_ins": I >= 2,
            "repeat3": has_repeat3(hyp),
        })
    out = {}
    for coh in ("dysarthric", "control"):
        sub = [r for r in rows if r["cohort"] == coh]
        if sub:
            out["patient" if coh == "dysarthric" else "control"] = _basic(sub)
    out["n_val"] = len(items)
    return out


def mean_metrics(vals, keys):
    out = {}
    for k in keys:
        xs = [v.get(k) for v in vals if v and v.get(k) is not None]
        out[k] = round(sum(xs) / len(xs), 6) if xs else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=os.environ.get("DSR_REPO", "."))
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--folds-csv", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--preds-manifest", required=True)
    ap.add_argument("--recompute-root", default=None)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arms", nargs="+", default=["B2", "B3"])
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--deltas", default="0,3,4,5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)

    repo = str(Path(args.repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from transformers import WhisperProcessor, LogitsProcessorList
    from src.eval import dsr_metrics as M
    from src.exp.gate_b_smoke import (build_audio_index, load_fold, load_manifest,
                                      make_model, pick)
    from src.audits.common import build_speaker_map, load_salt
    import soundfile as sf

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "units").mkdir(exist_ok=True)
    deltas = [float(x) for x in args.deltas.split(",") if x.strip() != ""]
    arms = list(args.arms)

    manifest = load_manifest(args.manifest)
    roots = [str(x) for x in args.audio_root]
    speakers = set()
    for root in roots:
        p = Path(root)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = build_audio_index(roots, anon)

    # Original 15-fold validation manifest: unique utt_ids per fold from the
    # frozen EXP001 predictions (one row per original validation utterance).
    val_ids = defaultdict(list)
    val_meta = {}
    with gzip.open(args.preds_manifest, "rt", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("system") != "B3":
                continue
            fold = d.get("fold_id")
            uid = d.get("utt_id")
            val_ids[fold].append(uid)
            val_meta[uid] = {"spk_anon": d.get("spk_anon"),
                             "cohort": d.get("cohort"),
                             "severity": d.get("severity_band")}
    fold_ids = sorted(val_ids)
    if args.folds:
        fold_ids = [f for f in fold_ids if f in set(args.folds)]
    if not fold_ids:
        raise SystemExit("no validation folds found")
    total_val = sum(len(val_ids[f]) for f in fold_ids)
    for fold in fold_ids:
        for uid in val_ids[fold]:
            if uid not in manifest:
                raise SystemExit(f"val utt missing from manifest: {fold}")
        # cross-check fold role: the held-out patient in the EXP001 LOSO
        # protocol is marked role=test (outer_test) in loso_15fold.csv; some
        # diagnostic folds use role=val.  Either way it must NOT be a train-only
        # speaker and it must be the exact held-out manifest speaker.
        fold_info = load_fold(args.folds_csv, fold)
        roles = fold_info["role"]
        spks = {manifest[u]["spk_anon"] for u in val_ids[fold]}
        for spk in spks:
            if roles.get(spk) not in ("test", "val"):
                raise SystemExit(f"fold-role mismatch for {fold}: {spk} role={roles.get(spk)}")

    # Missing checkpoints -> write missing list and finish gracefully.
    missing = []
    for arm in arms:
        for fold in fold_ids:
            p = Path(args.ckpt_root) / fold / arm / "best.pt"
            if not p.exists():
                missing.append(f"{fold}/{arm}/best.pt")
    if missing:
        rep = {"schema_version": "1.0", "status": "MISSING_CHECKPOINTS",
               "missing": missing, "arms": arms, "folds": fold_ids}
        (out_dir / "table1_eos_calibration.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md = ("# EXP001 Table 1 EOS calibration\n\n"
              "Status: MISSING_CHECKPOINTS — no inference run.\n\n"
              "Missing best.pt files:" + "\n" + "\n".join("- " + x for x in missing) + "\n")
        (out_dir / "table1_eos_calibration.md").write_text(md, encoding="utf-8")
        print("[eos] missing checkpoints:", len(missing), flush=True)
        return 0

    proc = WhisperProcessor.from_pretrained(args.model_dir, local_files_only=True)
    tok = proc.tokenizer
    eos_id = getattr(tok, "eos_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    # Precompute features per fold once, reused by B2/B3 and all deltas.
    fold_items = {}
    fold_feats = {}
    for fold in fold_ids:
        items = []
        for uid in val_ids[fold]:
            rec = manifest[uid]
            p = index[(rec["spk_anon"], rec["block"], rec["prompt_id"])]
            items.append({"utt_id": uid, "word": rec.get("word") or "",
                          "spk_anon": rec["spk_anon"],
                          "cohort": rec.get("cohort", "dysarthric")})
        fold_items[fold] = items
        if args.validate_only:
            continue
        if any(not (Path(out_dir / "units") /
                    f"{arm}__{fold}.json").exists() for arm in arms):
            feats = []
            for it in items:
                rec = manifest[it["utt_id"]]
                p = index[(rec["spk_anon"], rec["block"], rec["prompt_id"])]
                x, sr = sf.read(str(p), dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)
                feats.append(proc.feature_extractor(
                    x, sampling_rate=sr, return_tensors="pt").input_features[0])
            fold_feats[fold] = torch.stack(feats)
            print(f"[eos] feats {fold} n={len(items)}", flush=True)
        del items

    if args.validate_only:
        print(f"[eos] validate-only PASS folds={len(fold_ids)} rows={total_val} "
              f"arms={arms} checkpoints=all_present", flush=True)
        return 0

    for fold in fold_ids:
        for arm in arms:
            unit_path = out_dir / "units" / f"{arm}__{fold}.json"
            if unit_path.exists():
                unit = json.loads(unit_path.read_text(encoding="utf-8"))
            else:
                unit = {"arm": arm, "fold": fold, "deltas": {}}
            todo = [d for d in deltas if str(float(d)) not in unit["deltas"]]
            if not todo:
                continue
            ckpt_path = Path(args.ckpt_root) / fold / arm / "best.pt"
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model, wrapper = make_model(args.model_dir, arm)
            model.load_state_dict(ck["model"], strict=True)
            model = model.to(device).eval()
            unit["best_step"] = int((ck.get("state") or {}).get("best_step", -1))
            unit["best_val_loss"] = float((ck.get("state") or {}).get(
                "best_val_loss", float("nan")))
            feats = fold_feats[fold]
            items = fold_items[fold]
            for delta in todo:
                t0 = time.time()
                hyps = {}
                model.eval()
                with torch.no_grad():
                    for i in range(0, len(items), args.gen_batch):
                        batch = feats[i:i + args.gen_batch].to(device)
                        kw = dict(max_new_tokens=64, num_beams=1, do_sample=False)
                        if float(delta) != 0.0:
                            kw["logits_processor"] = LogitsProcessorList(
                                [EOSBias(eos_id, delta)])
                        seq = model.generate(batch, **kw)
                        texts = tok.batch_decode(seq, skip_special_tokens=True)
                        for j, t in enumerate(texts):
                            hyps[items[i + j]["utt_id"]] = str(t).strip()
                met = score_fold(items, hyps, M)
                met["delta"] = float(delta)
                met["elapsed_s"] = round(time.time() - t0, 2)
                unit["deltas"][str(float(delta))] = met
                tmp = unit_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(unit, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
                os.replace(tmp, unit_path)
                print(f"[eos] {arm} {fold} delta={delta} patient_macro_wer="
                      f"{(met.get('patient') or {}).get('macro_speaker_wer')} "
                      f"t={met['elapsed_s']}s", flush=True)
            del model, wrapper, ck
            torch.cuda.empty_cache()
        # release this fold's cached features only after all arms are done
        fold_feats.pop(fold, None)
        fold_items[fold] = None

    # Aggregate report (de-identified).
    metric_keys = ("macro_speaker_wer", "macro_speaker_cer", "wer_pooled", "cer_pooled",
                   "S", "D", "I", "S_pp", "D_pp", "I_pp", "exact_acc",
                   "empty_rate", "ins_any_rate", "multi_ins_rate", "repeat_loop_rate")
    report = {
        "schema_version": "1.0",
        "report": "EXP001 B2/B3 15-fold LOSO EOS calibration (de-identified aggregates)",
        "protocol_id": "loso_15fold_v1_1", "seed": 42,
        "model_id": "openai/whisper-small.en", "precision": "fp32_inference",
        "hardware_note": "r10 GPU1; FP32 inference; not mixed with Kaggle-T4 fp16",
        "max_new_tokens": 64, "decoding": "greedy_generate64_eos_bias",
        "eos_deltas": deltas, "arms": arms, "folds": fold_ids,
        "n_folds": len(fold_ids), "n_utterances_total": total_val,
        "val_manifest_source": "EXP001 predictions_seed42.jsonl.gz B3 per-fold rows",
        "note": ("该文件评测外层 11,436 条预测，仅作敏感性参考，严禁用于选择静态 δ；"
                 "EXP001 LOSO validation rows are dysarthric-cohort only; control "
                 "cohort is reported as null if absent, never fabricated."),
        "sensitivity_only": True,
        "not_for_static_delta_selection": True,
        "results": {},
    }
    for arm in arms:
        arm_res = {"per_delta": {}, "per_fold": {}}
        for fold in fold_ids:
            unit = json.loads((out_dir / "units" / f"{arm}__{fold}.json").read_text(
                encoding="utf-8"))
            arm_res["per_fold"][fold] = {
                "n_val": unit["deltas"][str(float(deltas[0]))].get("n_val"),
                "best_step": unit.get("best_step"),
                "best_val_loss": unit.get("best_val_loss"),
                "deltas": {str(float(d)): unit["deltas"][str(float(d))] for d in deltas},
            }
        for d in deltas:
            ds = str(float(d))
            vals = []
            for fold in fold_ids:
                unit = json.loads((out_dir / "units" / f"{arm}__{fold}.json").read_text(
                    encoding="utf-8"))
                vals.append(unit["deltas"][ds])
            entry = {"delta": float(d), "n_folds": len(vals)}
            for coh in ("patient", "control"):
                subs = [v.get(coh) for v in vals if v.get(coh)]
                if subs:
                    mm = mean_metrics(subs, metric_keys)
                    sdi = sum(float(v.get("S", 0)) + float(v.get("D", 0)) +
                              float(v.get("I", 0)) for v in subs)
                    rw = sum(float(v.get("ref_words", 0)) for v in subs)
                    mm["pooled_wer"] = round(sdi / max(rw, 1.0), 6)
                    mm["wer_pooled"] = mm["pooled_wer"]
                    entry[coh] = mm
                else:
                    entry[coh] = None
            base = None
            if str(float(0.0)) in arm_res["per_delta"]:
                base = arm_res["per_delta"][str(float(0.0))]
            arm_res["per_delta"][ds] = entry
            if base is not None and entry.get("patient") and base.get("patient"):
                p0, pd = base["patient"], entry["patient"]
                entry["eos_side_effects"] = {
                    "patient_wer_gain_pp": round(100.0 * (
                        p0["macro_speaker_wer"] - pd["macro_speaker_wer"]), 4),
                    "patient_cer_change": round(
                        pd["macro_speaker_cer"] - p0["macro_speaker_cer"], 6),
                    "S_pp_change": round(pd["S_pp"] - p0["S_pp"], 4),
                    "D_pp_change": round(pd["D_pp"] - p0["D_pp"], 4),
                    "I_pp_change": round(pd["I_pp"] - p0["I_pp"], 4),
                    "exact_change_pp": round(100.0 * (
                        pd["exact_acc"] - p0["exact_acc"]), 4),
                    "empty_change_pp": round(100.0 * (
                        pd["empty_rate"] - p0["empty_rate"]), 4),
                    "multi_ins_change_pp": round(100.0 * (
                        pd["multi_ins_rate"] - p0["multi_ins_rate"]), 4),
                    "control_wer_change_pp": (
                        None if not (entry.get("control") and base.get("control"))
                        else round(100.0 * (
                            entry["control"]["macro_speaker_wer"] -
                            base["control"]["macro_speaker_wer"]), 4)),
                }
        # delta=0 verification against frozen recompute reports
        if args.recompute_root:
            rp = Path(args.recompute_root) / f"recompute_{arm}.json"
            if rp.exists():
                rec = json.loads(rp.read_text(encoding="utf-8"))
                pf = ((rec.get("metrics") or {}).get(arm) or {}).get("per_fold") or {}
                diffs = []
                for fold in fold_ids:
                    want = (pf.get(fold) or {}).get("macro_speaker_wer")
                    pfd = (arm_res["per_fold"].get(fold) or {}).get("deltas") or {}
                    got = ((pfd.get("0.0") or {}).get("patient") or {}).get("macro_speaker_wer")
                    if want is not None and got is not None:
                        diffs.append(abs(float(want) - float(got)))
                arm_res["delta0_verification"] = {
                    "n_folds_compared": len(diffs),
                    "max_abs_diff": round(max(diffs), 8) if diffs else None,
                    "matched_within_1e-5": (max(diffs) <= 1e-5) if diffs else None,
                    "reference": f"recompute_{arm}.json per_fold.macro_speaker_wer",
                }
        report["results"][arm] = arm_res

    jtxt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    for bad in ("/" + "data/", "/" + "home/", "/" + "Users/", "/" + "root/", "/" + "tmp/", "C:" + chr(92)):
        if bad in jtxt:
            raise SystemExit("absolute path leak in report JSON: " + bad)
    for bad in ('"ref_text"', '"hyp_text"', '"hyp_norm"', '"word_text"'):
        if bad in jtxt:
            raise SystemExit("raw field leak: " + bad)
    (out_dir / "table1_eos_calibration.json").write_text(jtxt, encoding="utf-8")

    def fm(x, nd=4):
        return "—" if x is None else f"{x:.{nd}f}"

    L = []
    L.append("# EXP001 B2/B3 15-fold LOSO EOS Calibration (de-identified)\n")
    L.append("⚠️ 该文件评测外层 11,436 条预测，仅作敏感性参考，严禁用于选择静态 δ。\n")
    L.append(f"- protocol `loso_15fold_v1_1`; seed=42; FP32 inference; "
             f"greedy generate(64); EOS δ∈{deltas}; 15-fold validation rows = {total_val} "
             f"(original EXP001 per-fold manifest); model `openai/whisper-small.en`.\n")
    L.append("- Note: EXP001 LOSO validation manifest contains dysarthric rows only; "
             "control cohort is null (not fabricated).\n")
    L.append("## 15-fold mean metrics\n")
    L.append("| arm | δ | patient macro WER | patient macro CER | patient S/D/I pp | patient exact% | empty% | multi_ins% | control WER |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        for d in deltas:
            e = report["results"][arm]["per_delta"][str(float(d))]
            p = e.get("patient") or {}
            c = e.get("control") or {}
            L.append("| " + " | ".join([
                arm, f"{float(d):.1f}", fm(p.get("macro_speaker_wer")),
                fm(p.get("macro_speaker_cer")),
                f"{fm(p.get('S_pp'),2)}/{fm(p.get('D_pp'),2)}/{fm(p.get('I_pp'),2)}",
                fm(None if p.get("exact_acc") is None else 100 * p.get("exact_acc"), 2),
                fm(None if p.get("empty_rate") is None else 100 * p.get("empty_rate"), 2),
                fm(None if p.get("multi_ins_rate") is None else 100 * p.get("multi_ins_rate"), 2),
                fm(c.get("macro_speaker_wer"))]) + " |")
    L.append("")
    L.append("## Per-fold patient macro WER / CER (δ=0/3/4/5)\n")
    L.append("| arm | fold | n | " + " | ".join(f"δ{d:g} WER/CER" for d in deltas) + " |")
    L.append("|---|---|---|" + "---|" * len(deltas))
    for arm in arms:
        for fold in fold_ids:
            pf = report["results"][arm]["per_fold"][fold]
            cells = []
            for d in deltas:
                dd = pf["deltas"][str(float(d))]
                p = dd.get("patient") or {}
                cells.append(f"{fm(p.get('macro_speaker_wer'))}/{fm(p.get('macro_speaker_cer'))}")
            L.append("| " + " | ".join([arm, fold, str(pf.get("n_val"))] + cells) + " |")
    L.append("")
    L.append("## EOS side effects vs δ=0 (patient; 15-fold means)\n")
    L.append("| arm | δ | WER gain pp | CER Δ | S Δpp | D Δpp | I Δpp | exact Δpp | empty Δpp | multi_ins Δpp |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        for d in deltas:
            e = report["results"][arm]["per_delta"][str(float(d))]
            s = e.get("eos_side_effects")
            if not s:
                continue
            L.append("| " + " | ".join([
                arm, f"{float(d):.1f}", fm(s.get("patient_wer_gain_pp"), 2),
                fm(s.get("patient_cer_change"), 4), fm(s.get("S_pp_change"), 2),
                fm(s.get("D_pp_change"), 2), fm(s.get("I_pp_change"), 2),
                fm(s.get("exact_change_pp"), 2), fm(s.get("empty_change_pp"), 2),
                fm(s.get("multi_ins_change_pp"), 2)]) + " |")
    L.append("")
    for arm in arms:
        v = report["results"][arm].get("delta0_verification")
        if v:
            L.append(f"- {arm} δ=0 verification vs frozen recompute: "
                     f"n={v.get('n_folds_compared')}, max|Δ|={v.get('max_abs_diff')}, "
                     f"matched={v.get('matched_within_1e-5')}")
    md = "\n".join(L) + "\n"
    for bad in ("/" + "data/", "/" + "home/", "/" + "Users/", "/" + "root/", "/" + "tmp/", "C:" + chr(92)):
        if bad in md:
            raise SystemExit("absolute path leak in report MD: " + bad)
    (out_dir / "table1_eos_calibration.md").write_text(md, encoding="utf-8")
    print(f"[eos] COMPLETE elapsed={time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
