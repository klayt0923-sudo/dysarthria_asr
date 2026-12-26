#!/usr/bin/env python3
"""Zero-retrain diagnostics for completed EXP003 d1_v2 unit directories.

Reads a unit's best.pt + d1_report.json (+ the fold's val whitelist/manifest and
audio) and runs pure FP32 inference (no training).  Outputs JSON + Markdown with
ONLY aggregate statistics/rates/counts — never raw hypotheses/references, real
speaker ids, or audio.

  1. Fine-grained error anatomy (Table-1 style): S/D/I counts + pp, exact_acc,
     multi_ins% (I>=2), 5 prompt-kind classes (Digits / Commands / Radio /
     Common / UW) and duration buckets (1-2s / 2-3.5s / >=3.5s) WER, S/I.
  2. EOS logit-bias sweep (delta in 0.0,2.0,3.0,4.0,5.0,6.0) via a custom
     LogitsProcessor that adds delta to ONLY eos_token_id at each decode step;
     reports patient/control macro WER, S/D/I pp, exact_acc, multi_ins%.
     Use --skip-eos-sweep to run only the baseline (delta=0) diagnostics.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402
from transformers import LogitsProcessorList  # noqa: E402

import package_dataset_v2 as PKG  # noqa: E402
from src.models.exp003_probes import EOSBiasLogitsProcessor  # noqa: E402
from src.models.exp003_v2_adapters import (valid_frame_mask_from_samples,
                                          v2_forward, v2_load_state_dict)  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402
from src.train import run_exp003_v2_d1 as D1  # noqa: E402
from src.train.engine_v2 import file_sha256  # noqa: E402

PROMPT_CLASS = [
    ("digit", "Digits"),
    ("command_word", "Commands"),
    ("letter", "Radio"),
    ("common_word", "Common"),
    ("uncommon_word", "UW"),
]
DURATION_BUCKETS = [("1-2s", 1.0, 2.0), ("2-3.5s", 2.0, 3.5),
                    (">=3.5s", 3.5, float("inf"))]
EOS_DELTAS = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0)
MAX_NEW_TOKENS = 64
# real-speaker-id detector built from pieces so this source never contains an id
REAL_ID_RE = None


def _real_id_re():
    global REAL_ID_RE
    if REAL_ID_RE is None:
        REAL_ID_RE = __import__("re").compile("".join(
            ["\\b", "(?:", "C[FM]", "[0-9]{2}", "|", "[FM]", "[0-9]{2}", ")\\b"]))
    return REAL_ID_RE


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
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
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


def load_manifest(path):
    """Keep the FULL manifest row fields (mics/block/prompt_id/word/... are
    required by the whitelist validator and AuditedAudioView); dur_s -> float."""
    man = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in __import__("csv").DictReader(fh):
            row = dict(r)
            row["dur_s"] = float(row["dur_s"]) if row.get("dur_s") not in (None, "") else None
            man[row["utt_id"]] = row
    return man


def build_val_items(fold, args, manifest, tok=None):
    import csv as _csv
    import soundfile as sf
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    from src.train.run_loso_exp001 import build_labels
    from transformers import WhisperProcessor

    meta = {}
    with gzip.open(args.manifest, "rt", encoding="utf-8") as fh:
        for r in _csv.DictReader(fh):
            meta[r["utt_id"]] = {
                "block": r.get("block", ""), "prompt_id": r.get("prompt_id", ""),
                "word": r.get("word", ""), "prompt_kind": r.get("prompt_kind", ""),
                "dur_s": float(r["dur_s"]) if r.get("dur_s") not in (None, "") else None,
            }
    fold_roles, _ = PKG.load_fold_roles(args.fold_csv)
    reserved = PKG.load_reserved(args.reserved)
    bundles = json.loads(Path(args.bundle_sha_json).read_text(encoding="utf-8"))
    info = bundles["folds"][fold]
    bundle = PKG.verify_bundle_file(info["file"], info["sha256"], fold_roles, manifest,
                                    reserved, expected=D1.WHITELIST_EXPECTED[fold])
    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer if tok is None else tok
    roots = [str(r) for r in args.audio_root]
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    audio_index = build_audio_index(roots, anon)

    @lru_cache(maxsize=256)
    def base_feats(u):
        wav = audio_index[(manifest[u]["spk_anon"], meta[u]["block"], meta[u]["prompt_id"])]
        x, sr = sf.read(str(wav), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    @lru_cache(maxsize=4096)
    def base_samples(u):
        wav = audio_index[(manifest[u]["spk_anon"], meta[u]["block"], meta[u]["prompt_id"])]
        return int(sf.info(str(wav)).frames)

    checks = {"prechecked": 0, "rejected": 0}
    view = D1.AuditedAudioView(bundle, manifest, fold_roles, fold, reserved,
                               base_feats, base_samples, checks=checks)
    rows_by_id = {r["utt_id"]: r for r in bundle["rows"]}
    val_ids = sorted(r["utt_id"] for r in bundle["rows"] if r["role"] == "val")
    if len(val_ids) != D1.WHITELIST_EXPECTED[fold]["val"]:
        raise SystemExit("val whitelist count drift")
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    cache_path = None
    if args.feature_cache_dir:
        cache_path = Path(args.feature_cache_dir) / f"{fold}_val_features.pt"
        if cache_path.exists():
            c = torch.load(cache_path, map_location="cpu", weights_only=False)
            if c.get("utt_ids") != val_ids:
                raise SystemExit("feature cache utt_ids mismatch")
            feats = c["features"]
            items = []
            for i, uid in enumerate(val_ids):
                it = dict(c["meta"][i])
                it["features"] = feats[i]
                it["labels"] = c["labels"][i]
                it["sample_count"] = int(c["sample_counts"][i])
                items.append(it)
            return items, tok, {"prechecked": 0, "rejected": 0,
                                "cache_loaded": str(cache_path)}

    def labels_fn(u):
        return list(build_labels(tok, meta[u].get("word") or "", eot))

    items = []
    for uid in val_ids:
        row = rows_by_id[uid]
        items.append({
            "utt_id": uid, "speaker": row["spk_anon"],
            "severity": row.get("severity_band", ""), "cohort": row.get("cohort", ""),
            "prompt_kind": meta[uid].get("prompt_kind", ""),
            "dur_s": meta[uid].get("dur_s"),
            "word_text": meta[uid].get("word") or "",
            "features": view.features(uid), "labels": labels_fn(uid),
            "sample_count": view.sample_count(uid)})
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "utt_ids": val_ids,
            "features": torch.stack([it["features"] for it in items]),
            "labels": [it["labels"] for it in items],
            "sample_counts": [int(it["sample_count"]) for it in items],
            "meta": [{k: it[k] for k in ("utt_id", "speaker", "severity", "cohort",
                                          "prompt_kind", "dur_s", "word_text")}
                     for it in items],
        }, cache_path)
    return items, tok, checks


def generate_texts(model, val_items, tok, device, eos_id, delta, batch=8):
    was_training = model.training
    model.eval()
    hyps = {}
    try:
        with torch.no_grad():
            for i in range(0, len(val_items), batch):
                sub = val_items[i:i + batch]
                feats = torch.stack([it["features"] for it in sub]).to(device)
                mask = valid_frame_mask_from_samples(
                    [it["sample_count"] for it in sub], 1500).to(device)
                with v2_forward(valid_mask=mask, intervention=None):
                    kw = {"max_new_tokens": MAX_NEW_TOKENS, "num_beams": 1, "do_sample": False}
                    if float(delta) != 0.0:
                        kw["logits_processor"] = LogitsProcessorList(
                            [EOSBiasLogitsProcessor(eos_id, float(delta))])
                    seq = model.generate(feats, **kw)
                texts = tok.batch_decode(seq, skip_special_tokens=True)
                if len(texts) != len(sub):
                    raise RuntimeError("generate returned wrong number of texts")
                for it, t in zip(sub, texts):
                    hyps[it["utt_id"]] = str(t).strip()
        return hyps
    finally:
        model.train(was_training)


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


def score_rows(hyps, val_items, normalizer):
    rows = []
    for it in val_items:
        ref_str = normalizer(it["word_text"])
        hyp_str = normalizer(hyps.get(it["utt_id"], ""))
        ref = ref_str.split()
        hyp = hyp_str.split()
        S, D, I = align_counts(ref, hyp)
        rows.append({
            "spk": it["speaker"], "severity": it["severity"], "cohort": it["cohort"],
            "prompt_kind": it["prompt_kind"], "dur_s": it["dur_s"],
            "ref_words": len(ref), "hyp_words": len(hyp),
            "ref_chars": len(ref_str.replace(" ", "")),
            "char_edits": char_edits(ref_str, hyp_str),
            "S": S, "D": D, "I": I, "word_edits": S + D + I,
            "exact": (S + D + I) == 0, "ins_any": I >= 1, "multi_ins": I >= 2,
            "empty": len(hyp) == 0, "len1": len(hyp) == 1, "len2": len(hyp) == 2,
            "len_ge3": len(hyp) >= 3, "len_ge5": len(hyp) >= 5,
            "repeat3": has_repeat3(hyp),
        })
    return rows


def _basic(rows):
    if not rows:
        return {"n_utterances": 0, "n_speakers": 0, "ref_words": 0, "ref_chars": 0,
                "S": 0, "D": 0, "I": 0, "S_pp": 0.0, "D_pp": 0.0, "I_pp": 0.0,
                "wer_pooled": 0.0, "cer_pooled": 0.0,
                "macro_speaker_wer": None, "macro_speaker_cer": None,
                "patient_macro_wer": None, "control_macro_wer": None,
                "patient_macro_cer": None, "control_macro_cer": None,
                "exact_acc": 0.0, "empty_rate": 0.0, "ins_any_rate": 0.0,
                "multi_ins_rate": 0.0, "repeat_loop_rate": 0.0,
                "length_dist": {"empty": 0.0, "len1": 0.0, "len2": 0.0,
                                "len_ge3": 0.0, "len_ge5": 0.0}}
    n = len(rows)
    rw = sum(r["ref_words"] for r in rows)
    rc = sum(r["ref_chars"] for r in rows)
    S = sum(r["S"] for r in rows)
    D = sum(r["D"] for r in rows)
    I = sum(r["I"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    by_spk = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        b = by_spk[r["spk"]]
        b[0] += r["word_edits"]; b[1] += r["ref_words"]
        b[2] += r["char_edits"]; b[3] += r["ref_chars"]
    spk_wer = {k: v[0] / max(1, v[1]) for k, v in by_spk.items()}
    spk_cer = {k: v[2] / max(1, v[3]) for k, v in by_spk.items()}
    spk_cohort = {}
    for r in rows:
        spk_cohort[r["spk"]] = r["cohort"]
    pat = [spk_wer[k] for k in by_spk if spk_cohort.get(k) == "dysarthric"]
    ctl = [spk_wer[k] for k in by_spk if spk_cohort.get(k) == "control"]
    patc = [spk_cer[k] for k in by_spk if spk_cohort.get(k) == "dysarthric"]
    ctlc = [spk_cer[k] for k in by_spk if spk_cohort.get(k) == "control"]
    exact = sum(1 for r in rows if r["exact"]) / n
    return {
        "n_utterances": n, "n_speakers": len(by_spk), "ref_words": rw,
        "ref_chars": rc, "S": S, "D": D, "I": I,
        "S_pp": round(100.0 * S / max(1, rw), 4),
        "D_pp": round(100.0 * D / max(1, rw), 4),
        "I_pp": round(100.0 * I / max(1, rw), 4),
        "wer_pooled": round((S + D + I) / max(1, rw), 6),
        "cer_pooled": round(ce / max(1, rc), 6),
        "macro_speaker_wer": round(statistics.mean(spk_wer.values()), 6) if spk_wer else None,
        "macro_speaker_cer": round(statistics.mean(spk_cer.values()), 6) if spk_cer else None,
        "patient_macro_wer": round(statistics.mean(pat), 6) if pat else None,
        "control_macro_wer": round(statistics.mean(ctl), 6) if ctl else None,
        "patient_macro_cer": round(statistics.mean(patc), 6) if patc else None,
        "control_macro_cer": round(statistics.mean(ctlc), 6) if ctlc else None,
        "exact_acc": round(exact, 6),
        "empty_rate": round(sum(1 for r in rows if r["empty"]) / n, 6),
        "ins_any_rate": round(sum(1 for r in rows if r["ins_any"]) / n, 6),
        "multi_ins_rate": round(sum(1 for r in rows if r["multi_ins"]) / n, 6),
        "repeat_loop_rate": round(sum(1 for r in rows if r["repeat3"]) / n, 6),
        "length_dist": {
            "empty": round(sum(1 for r in rows if r["empty"]) / n, 6),
            "len1": round(sum(1 for r in rows if r["len1"]) / n, 6),
            "len2": round(sum(1 for r in rows if r["len2"]) / n, 6),
            "len_ge3": round(sum(1 for r in rows if r["len_ge3"]) / n, 6),
            "len_ge5": round(sum(1 for r in rows if r["len_ge5"]) / n, 6),
        },
    }


def _cohort_split(rows):
    out = {}
    for coh in ("dysarthric", "control"):
        sub = [r for r in rows if r["cohort"] == coh]
        out[coh] = _basic(sub)
    return out


def agg(rows):
    out = _basic(rows)
    out["cohorts"] = _cohort_split(rows)
    return out


def _speaker_rows(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["spk"]].append(r)
    out = []
    for spk in sorted(by):
        rs = by[spk]
        b = _basic(rs)
        out.append({
            "spk_anon": spk, "severity": rs[0]["severity"], "cohort": rs[0]["cohort"],
            "n_utterances": b["n_utterances"], "wer": b["wer_pooled"],
            "cer": b["cer_pooled"], "S": b["S"], "D": b["D"], "I": b["I"],
            "S_pp": b["S_pp"], "D_pp": b["D_pp"], "I_pp": b["I_pp"],
            "exact_acc": b["exact_acc"], "empty_rate": b["empty_rate"],
            "ins_any_rate": b["ins_any_rate"], "multi_ins_rate": b["multi_ins_rate"],
            "repeat_loop_rate": b["repeat_loop_rate"], "length_dist": b["length_dist"],
        })
    return out


def agg_full(rows):
    out = agg(rows)
    out["per_severity"] = {
        sev: _basic([r for r in rows if r["severity"] == sev])
        for sev in ("mild", "moderate", "severe", "profound", "control")
    }
    out["per_speaker"] = _speaker_rows(rows)
    return out


def _sweep_entry(delta, rows):
    a = _basic(rows)
    return {
        "delta": float(delta),
        "n_utterances": a["n_utterances"], "ref_words": a["ref_words"],
        "ref_chars": a["ref_chars"],
        "patient_macro_wer": a["patient_macro_wer"],
        "control_macro_wer": a["control_macro_wer"],
        "patient_macro_cer": a["patient_macro_cer"],
        "control_macro_cer": a["control_macro_cer"],
        "macro_speaker_wer": a["macro_speaker_wer"],
        "macro_speaker_cer": a["macro_speaker_cer"],
        "wer_pooled": a["wer_pooled"], "cer_pooled": a["cer_pooled"],
        "S": a["S"], "D": a["D"], "I": a["I"],
        "S_pp": a["S_pp"], "D_pp": a["D_pp"], "I_pp": a["I_pp"],
        "exact_acc": a["exact_acc"], "empty_rate": a["empty_rate"],
        "ins_any_rate": a["ins_any_rate"], "multi_ins_rate": a["multi_ins_rate"],
        "repeat_loop_rate": a["repeat_loop_rate"], "length_dist": a["length_dist"],
        "cohorts": _cohort_split(rows),
    }


def write_md(report, path):
    unit = report["unit"]
    L = ["# EXP003 d1_v2 zero-retrain checkpoint diagnostics (de-identified)\n",
         f"- unit: fold=`{unit['fold']}` variant=`{unit['variant']}` "
         f"best_pt_sha256=`{unit['best_sha256']}` val_ce=`{unit['val_ce']}` "
         f"n_val=`{unit['n_val']}`\n",
         "Definitions: S/D/I from word-level Levenshtein backtrace on normalized text; "
         "pp = 100*count/total_ref_words; exact_acc = fraction utts with 0 word edits; "
         "multi_ins% = P(I>=2). Word classes: digit=Digits, command_word=Commands, "
         "letter=Radio, common_word=Common, uncommon_word=UW.\n",
         "## 1) Baseline (delta=0) overall\n",
         "| n_utt | S / D / I | S/D/I pp | patient macro WER | control macro WER | exact_acc | multi_ins% | empty% |",
         "|---|---|---|---|---|---|---|---|"]
    b = report["baseline"]["overall"]
    L.append("| " + " | ".join([
        str(b["n_utterances"]), f"{b['S']} / {b['D']} / {b['I']}",
        f"{b['S_pp']:.2f} / {b['D_pp']:.2f} / {b['I_pp']:.2f}",
        f"{b['patient_macro_wer']:.4f}", f"{b['control_macro_wer']:.4f}",
        f"{b['exact_acc']:.4f}", f"{100*b['multi_ins_rate']:.2f}",
        f"{100*b['empty_rate']:.2f}"]) + " |")
    L.append("")
    L.append("### Word-class strata (baseline)\n")
    L.append("| Class | n_utt | WER(macro) | WER(pooled) | S count | I count | S pp | I pp | exact% | multi_ins% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for pk, label in PROMPT_CLASS:
        a = report["baseline"]["word_class"].get(pk) or {}
        if not a.get("n_utterances"):
            L.append(f"| {label} | 0 | — | — | — | — | — | — | — | — |")
            continue
        L.append("| " + " | ".join([
            label, str(a["n_utterances"]), f"{a['macro_speaker_wer']:.4f}",
            f"{a['wer_pooled']:.4f}", str(a["S"]), str(a["I"]),
            f"{a['S_pp']:.2f}", f"{a['I_pp']:.2f}",
            f"{100*a['exact_acc']:.2f}", f"{100*a['multi_ins_rate']:.2f}"]) + " |")
    L.append("")
    L.append("### Duration buckets (baseline)\n")
    L.append("| Bucket | n_utt | WER(macro) | WER(pooled) | S count | I count | S pp | I pp | exact% | multi_ins% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for label, _, _ in DURATION_BUCKETS:
        a = report["baseline"]["duration_buckets"].get(label) or {}
        if not a.get("n_utterances"):
            L.append(f"| {label} | 0 | — | — | — | — | — | — | — | — |")
            continue
        L.append("| " + " | ".join([
            label, str(a["n_utterances"]), f"{a['macro_speaker_wer']:.4f}",
            f"{a['wer_pooled']:.4f}", str(a["S"]), str(a["I"]),
            f"{a['S_pp']:.2f}", f"{a['I_pp']:.2f}",
            f"{100*a['exact_acc']:.2f}", f"{100*a['multi_ins_rate']:.2f}"]) + " |")
    L.append("")
    if report.get("eos_sweep") is None:
        L.append("## 2) EOS logit-bias sweep: SKIPPED (--skip-eos-sweep)\n")
    else:
        L.append("## 2) EOS logit-bias sweep (delta added to eos_token_id only)\n")
        L.append("| delta | patient macro WER | control macro WER | S / D / I pp | exact% | multi_ins% | empty% |")
        L.append("|---|---|---|---|---|---|---|")
        for row in report["eos_sweep"]:
            L.append("| " + " | ".join([
                f"{row['delta']:.1f}", f"{row['patient_macro_wer']:.4f}",
                f"{row['control_macro_wer']:.4f}",
                f"{row['S_pp']:.2f} / {row['D_pp']:.2f} / {row['I_pp']:.2f}",
                f"{100*row['exact_acc']:.2f}", f"{100*row['multi_ins_rate']:.2f}",
                f"{100*row['empty_rate']:.2f}"]) + " |")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold-csv", required=True)
    ap.add_argument("--reserved", action="append", required=True)
    ap.add_argument("--bundle-sha-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-eos-sweep", action="store_true")
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--reuse-json", default=None,
                    help="reuse baseline/detailed anatomy + existing delta rows from prior JSON")
    ap.add_argument("--feature-cache-dir", default=None)
    ap.add_argument("--prepare-features-only", action="store_true")
    ap.add_argument("--eos-deltas", default="0,2,3,4,5,6")
    ap.add_argument("--detail-deltas", default="0,3")
    args = ap.parse_args(argv)
    from src.eval import dsr_metrics as M
    eos_deltas = tuple(float(x) for x in args.eos_deltas.split(",") if x.strip() != "")
    detail_deltas = {float(x) for x in args.detail_deltas.split(",") if x.strip() != ""}

    unit_dir = Path(args.unit_dir)
    report_paths = [unit_dir / "d1_report.json"] + sorted(unit_dir.rglob("d1_report.json"))
    report_paths = [p for p in report_paths if p.exists()]
    if not report_paths:
        raise SystemExit("d1_report.json not found under --unit-dir")
    d1_report = json.loads(report_paths[0].read_text(encoding="utf-8"))
    variant = str(d1_report.get("variant", ""))
    fold = str(d1_report.get("fold", ""))
    supported_upper = {str(v).upper() for v in D1.SUPPORTED_VARIANTS}
    if variant.upper() not in supported_upper or fold not in D1.PLAN_FOLDS:
        raise SystemExit(f"unsupported unit fold/variant: {fold}/{variant}")
    best_paths = [unit_dir / "ckpt" / "best.pt"] + sorted(unit_dir.rglob("best.pt"))
    best_paths = [p for p in best_paths if p.exists()]
    if not best_paths:
        raise SystemExit("best.pt not found under --unit-dir")
    best_pt = best_paths[0]
    best_sha = file_sha256(best_pt)
    rep_best = (d1_report.get("restore") or {}).get("best_sha256")
    if rep_best and rep_best != best_sha:
        raise SystemExit("best.pt sha256 != d1_report restore.best_sha256")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(args.manifest)
    val_items, tok, checks_audio = build_val_items(fold, args, manifest)
    if args.prepare_features_only:
        print(json.dumps({"status": "CACHE_READY", "fold": fold, "n_val": len(val_items),
                          "checks": checks_audio}, ensure_ascii=False))
        return 0
    cfg_sha = D1.PINNED_CONFIG_SHA256
    payload = torch.load(best_pt, map_location="cpu", weights_only=False)
    saved_meta = payload.get("meta")
    if not isinstance(saved_meta, dict):
        raise SystemExit("best.pt has no metadata")
    if (str(saved_meta.get("variant", "")).upper() != variant.upper()
            or str(saved_meta.get("fold", "")) != fold
            or int(saved_meta.get("seed", -1)) != int(D1.SEED)
            or str(saved_meta.get("config_sha256")) != cfg_sha
            or str(saved_meta.get("base_sha256")) != D1.BASE_MODEL_SHA
            or str(saved_meta.get("precision")) not in ("fp16", "bf16", "fp32")):
        raise SystemExit("best.pt metadata mismatch")
    model = D1.build_unit_model(args.model_dir, variant, seed=D1.SEED, device=device)
    v2_load_state_dict(model, payload["model"], strict=True, meta=saved_meta,
                       expected_meta=saved_meta)
    if not args.reuse_json:
        val_ce = V2.evaluate_val_ce(model, val_items, device, max_batch=8)["val_ce_loss"]
    eos_id = getattr(tok, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", 50257)

    rows_by_delta = {}
    baseline = None
    old_sweep = {}
    if args.reuse_json:
        old = json.loads(Path(args.reuse_json).read_text(encoding="utf-8"))
        ou = old.get("unit") or {}
        if (str(ou.get("fold")) != fold or str(ou.get("variant")).upper() != variant
                or str(ou.get("best_sha256")) != best_sha
                or int(ou.get("n_val", -1)) != len(val_items)):
            raise SystemExit("reuse-json does not match this unit/best.pt")
        val_ce = float(ou["val_ce"])
        baseline = old["baseline"]
        old_sweep = {float(x["delta"]): x for x in (old.get("eos_sweep") or [])}

    detailed = {}
    eos_sweep = None
    if not args.skip_eos_sweep:
        eos_sweep = []
    deltas_to_run = list(eos_deltas) if not args.skip_eos_sweep else []
    if 0.0 not in deltas_to_run and baseline is None:
        deltas_to_run = [0.0] + deltas_to_run
    for delta in deltas_to_run:
        if float(delta) in old_sweep:
            ent = old_sweep[float(delta)]
            if eos_sweep is not None:
                eos_sweep.append(ent)
            continue
        hyps = generate_texts(model, val_items, tok, device, eos_id, delta,
                              batch=args.gen_batch)
        rows = score_rows(hyps, val_items, M.dsr_normalize)
        rows_by_delta[float(delta)] = rows
        if baseline is None and float(delta) == 0.0:
            baseline = {
                "delta": 0.0, "overall": agg_full(rows),
                "word_class": {}, "duration_buckets": {},
            }
            for pk, _label in PROMPT_CLASS:
                baseline["word_class"][pk] = agg([r for r in rows if r["prompt_kind"] == pk])
            for label, lo, hi in DURATION_BUCKETS:
                baseline["duration_buckets"][label] = agg(
                    [r for r in rows if r["dur_s"] is not None and lo <= r["dur_s"] < hi])
            baseline["n_duration_lt_1s_skipped"] = sum(
                1 for r in rows if r["dur_s"] is not None and r["dur_s"] < 1.0)
        if eos_sweep is not None:
            eos_sweep.append(_sweep_entry(delta, rows))
        if float(delta) in detail_deltas:
            detailed[str(float(delta))] = {
                "overall": agg_full(rows),
                "word_class": {pk: agg([r for r in rows if r["prompt_kind"] == pk])
                               for pk, _ in PROMPT_CLASS},
                "duration_buckets": {
                    label: agg([r for r in rows if r["dur_s"] is not None
                                and lo <= r["dur_s"] < hi])
                    for label, lo, hi in DURATION_BUCKETS},
            }
    if baseline is None:
        # e.g. --skip-eos-sweep without delta 0 in list: force baseline delta=0
        hyps0 = generate_texts(model, val_items, tok, device, eos_id, 0.0,
                               batch=args.gen_batch)
        rows0 = score_rows(hyps0, val_items, M.dsr_normalize)
        baseline = {
            "delta": 0.0, "overall": agg_full(rows0),
            "word_class": {}, "duration_buckets": {},
        }
        for pk, _label in PROMPT_CLASS:
            baseline["word_class"][pk] = agg([r for r in rows0 if r["prompt_kind"] == pk])
        for label, lo, hi in DURATION_BUCKETS:
            baseline["duration_buckets"][label] = agg(
                [r for r in rows0 if r["dur_s"] is not None and lo <= r["dur_s"] < hi])
        baseline["n_duration_lt_1s_skipped"] = sum(
            1 for r in rows0 if r["dur_s"] is not None and r["dur_s"] < 1.0)
        if not detailed:
            detailed["0.0"] = {
                "overall": baseline["overall"],
                "word_class": baseline["word_class"],
                "duration_buckets": baseline["duration_buckets"]}
    report = {
        "schema_version": "1.0",
        "report": "EXP003 d1_v2 checkpoint zero-retrain diagnostics (de-identified)",
        "unit": {"fold": fold, "variant": variant,
                 "unit_dir": str(unit_dir), "report_json": str(report_paths[0]),
                 "best_pt": str(best_pt), "best_sha256": best_sha,
                 "val_ce": val_ce, "n_val": len(val_items),
                 "device": device, "checks_audio": checks_audio},
        "definitions": {
            "S/D/I": "word Levenshtein backtrace on normalized text",
            "multi_ins": "P(I>=2)", "word_classes": {k: v for k, v in PROMPT_CLASS},
            "duration_buckets": [b[0] for b in DURATION_BUCKETS],
            "eos_deltas": list(eos_deltas),
            "detail_deltas": sorted(detail_deltas),
            "cer": "char-level Levenshtein on normalized text without spaces",
            "cohorts": "dysarthric vs control, computed separately",
        },
        "baseline": baseline,
        "detailed_deltas": detailed,
        "eos_sweep": eos_sweep,
        "eos_sweep_skipped": bool(args.skip_eos_sweep),
        "checks": {"n_val_expected": D1.WHITELIST_EXPECTED[fold]["val"],
                   "n_val": len(val_items),
                   "unique_utt_ids": len({it["utt_id"] for it in val_items})},
    }
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    write_md(report, out_md)
    jtxt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    mtxt = out_md.read_text(encoding="utf-8")
    for txt in (jtxt, mtxt):
        if _real_id_re().search(txt):
            raise SystemExit("sanitization failure: real-speaker-id pattern detected")
        for bad in ("ref_text", "hyp_text", "hyp_norm", "hyp_text_closed"):
            if f'"{bad}"' in txt:
                raise SystemExit(f"sanitization failure: raw field {bad} present")
    out_json.write_text(jtxt, encoding="utf-8")
    print(json.dumps({"status": "PASS", "unit": report["unit"],
                      "baseline_overall": baseline["overall"],
                      "eos_sweep": eos_sweep}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
