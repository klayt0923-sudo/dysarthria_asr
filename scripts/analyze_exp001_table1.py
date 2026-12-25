#!/usr/bin/env python3
"""EXP001 Table-1 error anatomy — pure-CPU, read-only, fully de-identified.

Reads predictions_seed42.jsonl.gz (45,744 rows, B0/B1/B2/B3 x 11,436), the raw
manifest and progress_state.json, then writes ONLY aggregate statistics, rates,
bucket counts and anonymous speaker ids (SPK_xxx).  No raw hypothesis/reference
text, no real speaker ids, no audio are written anywhere.

Dimensions:
  1. S/D/I decomposition + hyp length / repetition / multi-word insertion rates
  2. severity strata + all-15 anonymous patients B2 vs B3 ranking
  3. prompt-kind word classes (Digits / Computer Commands / Radio / Common / UW)
  4. audio duration buckets (B2 vs B3; long-drawl amplification check)
  5. B2 vs B3 per-utterance win/loss matrix + 15-fold convergence dynamics
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SYSTEMS = ("B0", "B1", "B2", "B3")
TRAINED_ARMS = ("B1", "B2", "B3")
SEVERITIES = ("mild", "moderate", "severe", "profound")
PROMPT_CLASS = [
    ("digit", "Digits"),
    ("command_word", "Computer Commands"),
    ("letter", "Radio"),
    ("common_word", "Common"),
    ("uncommon_word", "Uncommon (UW)"),
]
DURATION_BUCKETS = [
    ("<1.0s", 0.0, 1.0),
    ("1.0-2.0s", 1.0, 2.0),
    ("2.0-3.5s", 2.0, 3.5),
    (">=3.5s", 3.5, float("inf")),
]
# real-speaker-id detector built from pieces so this source never contains an id
REAL_ID_RE = re.compile("".join(["\\b", "(?:", "C[FM]", "[0-9]{2}", "|", "[FM]", "[0-9]{2}", ")\\b"]))
RAW_FIELDS = ("ref_text", "hyp_text", "hyp_text_closed", "ref_norm", "hyp_norm",
              "hyp_closed_norm")


def align_counts(ref, hyp):
    """Word-level Levenshtein backtrace -> (Substitutions, Deletions, Insertions)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            v = prev[j - 1] + cost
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


def load_manifest(path):
    man = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            man[r["utt_id"]] = {
                "dur_s": float(r["dur_s"]) if r.get("dur_s") not in (None, "") else None,
                "prompt_kind": r.get("prompt_kind", ""),
                "spk_anon": r.get("spk_anon", ""),
                "severity_band": r.get("severity_band", ""),
            }
    return man


def load_predictions(path, manifest):
    rows = {s: [] for s in SYSTEMS}
    ids_by_sys = {}
    n_raw = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            n_raw += 1
            sysn = r["system"]
            if sysn not in rows:
                continue
            uid = r["utt_id"]
            man = manifest.get(uid, {})
            ref = (r.get("ref_norm") or "").split()
            hyp = (r.get("hyp_norm") or "").split()
            S, D, I = align_counts(ref, hyp)
            w_edits = S + D + I
            ref_chars = int(r.get("n_ref_chars") or 0)
            char_edits = int(r.get("edits_char") or 0)
            dur = man.get("dur_s")
            rows[sysn].append({
                "utt_id": uid, "spk": r.get("spk_anon") or man.get("spk_anon", ""),
                "severity": r.get("severity_band") or man.get("severity_band", ""),
                "prompt_kind": r.get("prompt_kind") or man.get("prompt_kind", ""),
                "dur_s": dur,
                "ref_words": len(ref), "hyp_words": len(hyp),
                "ref_chars": ref_chars, "char_edits": char_edits,
                "S": S, "D": D, "I": I, "word_edits": w_edits,
                "stored_word_edits": int(r.get("edits_word") or 0),
                "exact": w_edits == 0,
                "ins_any": I >= 1, "multi_ins": I >= 2,
                "repeat3": has_repeat3(hyp),
                "empty": len(hyp) == 0,
                "len1": len(hyp) == 1, "len2": len(hyp) == 2,
                "len_ge3": len(hyp) >= 3, "len_ge5": len(hyp) >= 5,
                "closed_exact": bool(r.get("closed_exact_match", False)),
            })
            ids_by_sys.setdefault(sysn, set()).add(uid)
    return rows, ids_by_sys, n_raw


def agg(rows):
    if not rows:
        return {"n_utterances": 0, "n_speakers": 0, "ref_words": 0,
                "S": 0, "D": 0, "I": 0, "S_pp": 0.0, "D_pp": 0.0, "I_pp": 0.0,
                "wer_pooled": 0.0, "cer_pooled": 0.0,
                "macro_speaker_wer": 0.0, "macro_speaker_cer": 0.0,
                "exact_match_acc": 0.0, "one_minus_exact_match_acc": 0.0,
                "exact_minus_wer_pp": 0.0, "empty_rate": 0.0, "len1_rate": 0.0,
                "len2_rate": 0.0, "len_ge3_rate": 0.0, "len_ge5_rate": 0.0,
                "repeat_loop_rate": 0.0, "ins_any_rate": 0.0, "multi_ins_rate": 0.0,
                "closed_exact_match_acc": 0.0}
    n = len(rows)
    ref_w = sum(r["ref_words"] for r in rows)
    S = sum(r["S"] for r in rows)
    D = sum(r["D"] for r in rows)
    I = sum(r["I"] for r in rows)
    ref_c = sum(r["ref_chars"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    by_spk = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # edits, ref_w, char_edits, ref_c, n, exact
    for r in rows:
        b = by_spk[r["spk"]]
        b[0] += r["word_edits"]
        b[1] += r["ref_words"]
        b[2] += r["char_edits"]
        b[3] += r["ref_chars"]
        b[4] += 1
        b[5] += 1 if r["exact"] else 0
    spk_wer = [b[0] / max(1, b[1]) for b in by_spk.values()]
    spk_cer = [b[2] / max(1, b[3]) for b in by_spk.values()]
    exact = sum(1 for r in rows if r["exact"]) / n
    out = {
        "n_utterances": n,
        "n_speakers": len(by_spk),
        "ref_words": ref_w,
        "S": S, "D": D, "I": I,
        "S_pp": round(100.0 * S / max(1, ref_w), 4),
        "D_pp": round(100.0 * D / max(1, ref_w), 4),
        "I_pp": round(100.0 * I / max(1, ref_w), 4),
        "wer_pooled": round((S + D + I) / max(1, ref_w), 6),
        "cer_pooled": round(ce / max(1, ref_c), 6),
        "macro_speaker_wer": round(statistics.mean(spk_wer), 6),
        "macro_speaker_cer": round(statistics.mean(spk_cer), 6),
        "exact_match_acc": round(exact, 6),
        "one_minus_exact_match_acc": round(1.0 - exact, 6),
        "exact_minus_wer_pp": round(100.0 * ((1.0 - exact) - (S + D + I) / max(1, ref_w)), 4),
        "empty_rate": round(sum(1 for r in rows if r["empty"]) / n, 6),
        "len1_rate": round(sum(1 for r in rows if r["len1"]) / n, 6),
        "len2_rate": round(sum(1 for r in rows if r["len2"]) / n, 6),
        "len_ge3_rate": round(sum(1 for r in rows if r["len_ge3"]) / n, 6),
        "len_ge5_rate": round(sum(1 for r in rows if r["len_ge5"]) / n, 6),
        "repeat_loop_rate": round(sum(1 for r in rows if r["repeat3"]) / n, 6),
        "ins_any_rate": round(sum(1 for r in rows if r["ins_any"]) / n, 6),
        "multi_ins_rate": round(sum(1 for r in rows if r["multi_ins"]) / n, 6),
        "closed_exact_match_acc": round(sum(1 for r in rows if r["closed_exact"]) / n, 6),
    }
    return out


def diff_b2_b3(by_sys, key, getter):
    return round((getter(by_sys["B2"]) - getter(by_sys["B3"])), 6)


def diff_pp(by_sys, getter):
    return round(100.0 * (getter(by_sys["B2"]) - getter(by_sys["B3"])), 4)


def group_table(rows_by_sys, key_fn, keys):
    out = {}
    for k in keys:
        sub = {s: [r for r in rows_by_sys[s] if key_fn(r) == k] for s in SYSTEMS}
        by = {s: agg(sub[s]) for s in SYSTEMS}
        d = {
            "n_utterances": {s: by[s]["n_utterances"] for s in SYSTEMS},
            "systems": by,
            "B2_minus_B3": {
                "macro_speaker_wer_pp": diff_pp(by, lambda x: x["macro_speaker_wer"]),
                "wer_pooled_pp": diff_pp(by, lambda x: x["wer_pooled"]),
                "macro_speaker_cer_pp": diff_pp(by, lambda x: x["macro_speaker_cer"]),
                "exact_match_acc_pp": diff_pp(by, lambda x: x["exact_match_acc"]),
                "ins_any_rate_pp": diff_pp(by, lambda x: x["ins_any_rate"]),
                "multi_ins_rate_pp": diff_pp(by, lambda x: x["multi_ins_rate"]),
                "S_pp_diff": round(by["B2"]["S_pp"] - by["B3"]["S_pp"], 4),
                "D_pp_diff": round(by["B2"]["D_pp"] - by["B3"]["D_pp"], 4),
                "I_pp_diff": round(by["B2"]["I_pp"] - by["B3"]["I_pp"], 4),
            },
        }
        out[k] = d
    return out


def speaker_table(rows_by_sys):
    spk_meta = {}
    per = {}
    for s in ("B2", "B3"):
        by_spk = defaultdict(list)
        for r in rows_by_sys[s]:
            by_spk[r["spk"]].append(r)
        per[s] = {}
        for spk, rs in by_spk.items():
            spk_meta[spk] = rs[0]["severity"]
            by_spk2 = rs
            per[s][spk] = {
                "wer": round(sum(r["word_edits"] for r in by_spk2) / max(1, sum(r["ref_words"] for r in by_spk2)), 6),
                "cer": round(sum(r["char_edits"] for r in by_spk2) / max(1, sum(r["ref_chars"] for r in by_spk2)), 6),
                "n_utterances": len(by_spk2),
                "multi_ins_rate": round(sum(1 for r in by_spk2 if r["multi_ins"]) / len(by_spk2), 6),
            }
    out = []
    for spk in sorted(per["B2"]):
        b2, b3 = per["B2"][spk], per["B3"][spk]
        out.append({
            "spk_anon": spk, "severity": spk_meta.get(spk, ""),
            "n_utterances": b2["n_utterances"],
            "B2_wer": b2["wer"], "B3_wer": b3["wer"],
            "B2_minus_B3_wer_pp": round(100.0 * (b2["wer"] - b3["wer"]), 4),
            "B2_cer": b2["cer"], "B3_cer": b3["cer"],
            "B2_multi_ins_rate": b2["multi_ins_rate"],
            "B3_multi_ins_rate": b3["multi_ins_rate"],
        })
    out.sort(key=lambda x: (-x["B2_minus_B3_wer_pp"], x["spk_anon"]))
    return out


def duration_table(rows_by_sys):
    out = {}
    for label, lo, hi in DURATION_BUCKETS:
        def in_bucket(r):
            return r["dur_s"] is not None and (lo <= r["dur_s"] < hi)
        sub = {s: [r for r in rows_by_sys[s] if in_bucket(r)] for s in SYSTEMS}
        by = {s: agg(sub[s]) for s in SYSTEMS}
        for s in SYSTEMS:
            a = by[s]
            err = a.get("S", 0) + a.get("D", 0) + a.get("I", 0)
            a["ins_share_of_errors"] = round(a.get("I", 0) / max(1, err), 6)
        out[label] = {
            "n_utterances": {s: by[s]["n_utterances"] for s in SYSTEMS},
            "systems": by,
            "B2_minus_B3": {
                "wer_pooled_pp": diff_pp(by, lambda x: x["wer_pooled"]),
                "macro_speaker_wer_pp": diff_pp(by, lambda x: x["macro_speaker_wer"]),
                "macro_speaker_cer_pp": diff_pp(by, lambda x: x["macro_speaker_cer"]),
                "ins_share_pp": diff_pp(by, lambda x: x["ins_share_of_errors"]),
                "multi_ins_rate_pp": diff_pp(by, lambda x: x["multi_ins_rate"]),
                "exact_match_acc_pp": diff_pp(by, lambda x: x["exact_match_acc"]),
            },
        }
    return out


def win_loss_matrix(rows_by_sys):
    b2 = {r["utt_id"]: r for r in rows_by_sys["B2"]}
    b3 = {r["utt_id"]: r for r in rows_by_sys["B3"]}
    ids = sorted(set(b2) & set(b3))
    c = Counter()
    both_wrong_edits = Counter()
    for u in ids:
        a, b = b2[u], b3[u]
        if a["exact"] and b["exact"]:
            c["both_correct"] += 1
        elif (not a["exact"]) and b["exact"]:
            c["B3_fixed"] += 1
        elif a["exact"] and (not b["exact"]):
            c["B3_broke"] += 1
        else:
            c["both_wrong"] += 1
            if b["word_edits"] < a["word_edits"]:
                both_wrong_edits["B3_smaller_edits"] += 1
            elif b["word_edits"] > a["word_edits"]:
                both_wrong_edits["B3_larger_edits"] += 1
            else:
                both_wrong_edits["equal_edits"] += 1
    n = len(ids)
    return {
        "n_utterances": n,
        "counts": dict(c),
        "rates": {k: round(v / n, 6) for k, v in c.items()},
        "both_wrong_edit_compare": {
            "n_both_wrong": c["both_wrong"],
            "counts": dict(both_wrong_edits),
            "rates_within_both_wrong": {
                k: round(v / max(1, c["both_wrong"]), 6) for k, v in both_wrong_edits.items()},
            "B3_smaller_edits_overall_rate": round(
                both_wrong_edits["B3_smaller_edits"] / n, 6),
        },
    }


def convergence(progress_path):
    st = json.load(open(progress_path, encoding="utf-8"))
    comp = st.get("completed", {})
    out = {}
    for arm in TRAINED_ARMS:
        entries = []
        for k, e in sorted(comp.items()):
            if ("|" + arm + "|") not in k:
                continue
            epochs = float(e.get("epochs_run") or 0.0)
            evals_reached = int(math.floor(2.0 * epochs + 1e-9))
            entries.append({
                "fold_id": e.get("fold_id"), "system": arm,
                "best_step": e.get("best_step"),
                "final_step": e.get("final_step"),
                "loaded_best_step": e.get("loaded_best_step"),
                "epochs_run": round(epochs, 4),
                "evals_reached": evals_reached,
                "early_stopped": evals_reached < 20,
                "elapsed_s": e.get("elapsed_s"),
                "elapsed_min": round(float(e.get("elapsed_s") or 0.0) / 60.0, 2),
            })

        def stat(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return None
            return {"min": min(vals), "median": statistics.median(vals),
                    "mean": round(statistics.mean(vals), 3), "max": max(vals)}

        out[arm] = {
            "n_folds": len(entries),
            "best_step": stat([e["best_step"] for e in entries]),
            "final_step": stat([e["final_step"] for e in entries]),
            "epochs_run": stat([e["epochs_run"] for e in entries]),
            "evals_reached": stat([e["evals_reached"] for e in entries]),
            "median_early_stop_eval_round": statistics.median(
                [e["evals_reached"] for e in entries]) if entries else None,
            "early_stopped_folds": sum(1 for e in entries if e["early_stopped"]),
            "elapsed_s": stat([e["elapsed_s"] for e in entries]),
            "elapsed_min": stat([e["elapsed_min"] for e in entries]),
            "elapsed_total_h": round(sum(e["elapsed_s"] or 0.0 for e in entries) / 3600.0, 3),
            "per_fold": entries,
        }
    return out


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def write_md(report, path):
    ov = report["overall"]
    b23 = report["B2_B3_gap_decomposition"]
    L = []
    L.append("# EXP001 Table 1 — Error Anatomy (de-identified aggregate report)\n")
    L.append("Source: `predictions_seed42.jsonl.gz` (45,744 rows: B0/B1/B2/B3 x 11,436), "
             "manifest + progress_state. Only aggregate numbers, rates, counts and anonymous "
             "`SPK_xxx` ids are present; no raw text/audio/real ids.\n")
    L.append("Definitions: word errors from Levenshtein backtrace on normalized words "
             "(S/D/I); contributions S_pp/D_pp/I_pp = 100 * count / total ref words; "
             "`exact_match_acc` = fraction utts with 0 word edits; `ins_any_rate` = P(I>=1); "
             "`multi_ins_rate` = P(I>=2); `repeat_loop_rate` = P(same word repeated >=3 consecutively); "
             "`cls` mapping: digit=Digits, command_word=Computer Commands, letter=Radio, "
             "common_word=Common, uncommon_word=Uncommon (UW).\n")
    L.append("## 1) Overall S/D/I + multi-word hallucination (B0/B1/B2/B3)\n")
    L.append("| System | n_utt | ref_words | S | D | I | S pp | D pp | I pp | pooled WER | pooled CER | macro WER | macro CER | exact_acc | 1-exact | (1-exact)-WER pp | empty% | len1% | len2% | >=3% | >=5% | repeat3% | ins_any% | multi_ins% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SYSTEMS:
        a = ov[s]
        L.append("| " + " | ".join([
            s, str(a["n_utterances"]), str(a["ref_words"]), str(a["S"]), str(a["D"]), str(a["I"]),
            fmt(a["S_pp"], 2), fmt(a["D_pp"], 2), fmt(a["I_pp"], 2),
            fmt(a["wer_pooled"]), fmt(a["cer_pooled"]), fmt(a["macro_speaker_wer"]),
            fmt(a["macro_speaker_cer"]), fmt(a["exact_match_acc"]),
            fmt(a["one_minus_exact_match_acc"]), fmt(a["exact_minus_wer_pp"], 2),
            fmt(100 * a["empty_rate"], 2), fmt(100 * a["len1_rate"], 2),
            fmt(100 * a["len2_rate"], 2), fmt(100 * a["len_ge3_rate"], 2),
            fmt(100 * a["len_ge5_rate"], 2), fmt(100 * a["repeat_loop_rate"], 2),
            fmt(100 * a["ins_any_rate"], 2), fmt(100 * a["multi_ins_rate"], 2)]) + " |")
    L.append("")
    L.append("B2 minus B3 decomposition (pp): " + json.dumps(b23, ensure_ascii=False) + "\n")
    L.append("## 2a) Severity strata (all arms macro WER; B2/B3 detail)\n")
    L.append("| Severity | n_utt | B0 WER | B1 WER | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% | B2 S/D/I pp | B3 S/D/I pp |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sev in SEVERITIES:
        g = report["severity"][sev]
        b2, b3 = g["systems"]["B2"], g["systems"]["B3"]
        L.append("| " + " | ".join([
            sev, str(g["n_utterances"]["B2"]),
            fmt(g["systems"]["B0"]["macro_speaker_wer"]), fmt(g["systems"]["B1"]["macro_speaker_wer"]),
            fmt(b2["macro_speaker_wer"]), fmt(b3["macro_speaker_wer"]),
            fmt(g["B2_minus_B3"]["macro_speaker_wer_pp"], 2),
            fmt(b2["macro_speaker_cer"]), fmt(b3["macro_speaker_cer"]),
            fmt(100 * b2["exact_match_acc"], 2), fmt(100 * b3["exact_match_acc"], 2),
            fmt(100 * b2["multi_ins_rate"], 2), fmt(100 * b3["multi_ins_rate"], 2),
            f"{fmt(b2['S_pp'],1)}/{fmt(b2['D_pp'],1)}/{fmt(b2['I_pp'],1)}",
            f"{fmt(b3['S_pp'],1)}/{fmt(b3['D_pp'],1)}/{fmt(b3['I_pp'],1)}"]) + " |")
    L.append("")
    L.append("## 2b) Anonymous patient ranking (B2 vs B3 WER, sorted by B2-B3)\n")
    L.append("| spk_anon | severity | n_utt | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in report["speaker_ranking"]:
        L.append("| " + " | ".join([
            r["spk_anon"], r["severity"], str(r["n_utterances"]),
            fmt(r["B2_wer"]), fmt(r["B3_wer"]), fmt(r["B2_minus_B3_wer_pp"], 2),
            fmt(r["B2_cer"]), fmt(r["B3_cer"])]) + " |")
    L.append("")
    L.append("## 3) Word-class strata (prompt_kind; WER = macro speaker WER)\n")
    L.append("| Class | n_utt | B0 WER | B1 WER | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% | B2 S/D/I pp | B3 S/D/I pp |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pk, label in PROMPT_CLASS:
        g = report["word_class"][pk]
        b2, b3 = g["systems"]["B2"], g["systems"]["B3"]
        L.append("| " + " | ".join([
            label, str(g["n_utterances"]["B2"]),
            fmt(g["systems"]["B0"]["macro_speaker_wer"]), fmt(g["systems"]["B1"]["macro_speaker_wer"]),
            fmt(b2["macro_speaker_wer"]), fmt(b3["macro_speaker_wer"]),
            fmt(g["B2_minus_B3"]["macro_speaker_wer_pp"], 2),
            fmt(b2["macro_speaker_cer"]), fmt(b3["macro_speaker_cer"]),
            fmt(100 * b2["exact_match_acc"], 2), fmt(100 * b3["exact_match_acc"], 2),
            fmt(100 * b2["multi_ins_rate"], 2), fmt(100 * b3["multi_ins_rate"], 2),
            f"{fmt(b2['S_pp'],1)}/{fmt(b2['D_pp'],1)}/{fmt(b2['I_pp'],1)}",
            f"{fmt(b3['S_pp'],1)}/{fmt(b3['D_pp'],1)}/{fmt(b3['I_pp'],1)}"]) + " |")
    L.append("")
    L.append("## 4) Audio duration buckets (B2 vs B3)\n")
    L.append("| Bucket | n_utt(B2/B3) | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 Ins share% | B3 Ins share% | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, _, _ in DURATION_BUCKETS:
        g = report["duration_buckets"][label]
        b2, b3 = g["systems"]["B2"], g["systems"]["B3"]
        L.append("| " + " | ".join([
            label, f"{g['n_utterances']['B2']}/{g['n_utterances']['B3']}",
            fmt(b2["wer_pooled"]), fmt(b3["wer_pooled"]),
            fmt(g["B2_minus_B3"]["wer_pooled_pp"], 2),
            fmt(b2["macro_speaker_cer"]), fmt(b3["macro_speaker_cer"]),
            fmt(100 * b2["ins_share_of_errors"], 2), fmt(100 * b3["ins_share_of_errors"], 2),
            fmt(100 * b2["exact_match_acc"], 2), fmt(100 * b3["exact_match_acc"], 2),
            fmt(100 * b2["multi_ins_rate"], 2), fmt(100 * b3["multi_ins_rate"], 2)]) + " |")
    L.append("")
    wl = report["win_loss_matrix"]
    L.append("## 5a) B2 vs B3 per-utterance win/loss matrix\n")
    L.append("| Cell | count | rate |")
    L.append("|---|---|---|")
    for k in ("both_correct", "B3_fixed", "B3_broke", "both_wrong"):
        L.append(f"| {k} | {wl['counts'].get(k,0)} | {fmt(wl['rates'].get(k,0),4)} |")
    L.append("")
    L.append("Both-wrong edit-distance comparison: " + json.dumps(
        wl["both_wrong_edit_compare"], ensure_ascii=False) + "\n")
    L.append("## 5b) Convergence dynamics (15 folds per arm)\n")
    L.append("| Arm | folds | best_step median (min-max) | final_step median (min-max) | epochs median | evals_reached median | early_stopped folds | elapsed median min (min-max) | total h |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in TRAINED_ARMS:
        c = report["convergence"][arm]
        def rng(stat):
            if not stat:
                return "—"
            return f"{stat['median']} ({stat['min']}-{stat['max']})"
        L.append("| " + " | ".join([
            arm, str(c["n_folds"]), rng(c["best_step"]), rng(c["final_step"]),
            rng(c["epochs_run"]), rng(c["evals_reached"]),
            str(c["early_stopped_folds"]), rng(c["elapsed_min"]),
            fmt(c["elapsed_total_h"], 2)]) + " |")
    L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--progress-state", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args(argv)
    manifest = load_manifest(args.manifest)
    rows, ids_by_sys, n_raw = load_predictions(args.preds, manifest)
    checks = {
        "n_raw_rows": n_raw,
        "per_system": {s: len(rows[s]) for s in SYSTEMS},
        "unique_utt_ids_per_system": {s: len(ids_by_sys.get(s, set())) for s in SYSTEMS},
        "same_utt_set_all_systems": len({frozenset(v) for v in ids_by_sys.values()}) == 1,
        "stored_vs_recomputed_word_edits_mismatch": {
            s: sum(1 for r in rows[s] if r["word_edits"] != r["stored_word_edits"]) for s in SYSTEMS},
        "duration_missing": {s: sum(1 for r in rows[s] if r["dur_s"] is None) for s in SYSTEMS},
    }
    if n_raw != 45744 or not checks["same_utt_set_all_systems"] or \
            any(v != 11436 for v in checks["unique_utt_ids_per_system"].values()):
        raise SystemExit(f"row/id checks failed: {checks}")
    overall = {s: agg(rows[s]) for s in SYSTEMS}
    ref_words = overall["B2"]["ref_words"]
    b23 = {
        "wer_pooled_gap_pp": round(100.0 * (overall["B2"]["wer_pooled"] - overall["B3"]["wer_pooled"]), 4),
        "macro_speaker_wer_gap_pp": round(100.0 * (overall["B2"]["macro_speaker_wer"] - overall["B3"]["macro_speaker_wer"]), 4),
        "S_gap_pp": round(overall["B2"]["S_pp"] - overall["B3"]["S_pp"], 4),
        "D_gap_pp": round(overall["B2"]["D_pp"] - overall["B3"]["D_pp"], 4),
        "I_gap_pp": round(overall["B2"]["I_pp"] - overall["B3"]["I_pp"], 4),
        "one_minus_exact_gap_pp": round(100.0 * (overall["B2"]["one_minus_exact_match_acc"] - overall["B3"]["one_minus_exact_match_acc"]), 4),
        "ins_any_rate_gap_pp": round(100.0 * (overall["B2"]["ins_any_rate"] - overall["B3"]["ins_any_rate"]), 4),
        "multi_ins_rate_gap_pp": round(100.0 * (overall["B2"]["multi_ins_rate"] - overall["B3"]["multi_ins_rate"]), 4),
        "repeat_loop_gap_pp": round(100.0 * (overall["B2"]["repeat_loop_rate"] - overall["B3"]["repeat_loop_rate"]), 4),
    }
    report = {
        "schema_version": "1.0",
        "report": "EXP001 Table 1 error anatomy (de-identified aggregate)",
        "seed": 42,
        "systems": list(SYSTEMS),
        "definitions": {
            "S/D/I": "word-level Levenshtein backtrace on normalized text",
            "pp": "percentage points = 100 * count / total reference words",
            "exact_match_acc": "fraction of utterances with zero word edits",
            "ins_any_rate": "P(I>=1)", "multi_ins_rate": "P(I>=2)",
            "repeat_loop_rate": "P(same word repeated >=3 times consecutively)",
            "word_classes": {k: v for k, v in PROMPT_CLASS},
            "duration_buckets": [b[0] for b in DURATION_BUCKETS],
        },
        "data_checks": checks,
        "overall": overall,
        "B2_B3_gap_decomposition": b23,
        "severity": group_table(rows, lambda r: r["severity"], SEVERITIES),
        "speaker_ranking": speaker_table(rows),
        "word_class": group_table(rows, lambda r: r["prompt_kind"], [k for k, _ in PROMPT_CLASS]),
        "duration_buckets": duration_table(rows),
        "win_loss_matrix": win_loss_matrix(rows),
        "convergence": convergence(args.progress_state),
    }
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    jtxt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    write_md(report, out_md)
    mtxt = out_md.read_text(encoding="utf-8")
    # de-identification self-check: no real speaker id and no raw text fields
    for txt in (jtxt, mtxt):
        if REAL_ID_RE.search(txt):
            raise SystemExit("sanitization failure: real-speaker-id pattern detected")
        for bad in RAW_FIELDS:
            if f'"{bad}"' in txt:
                raise SystemExit(f"sanitization failure: raw field {bad} present")
    out_json.write_text(jtxt, encoding="utf-8")
    print(json.dumps({
        "status": "PASS", "checks": checks,
        "B2_B3_gap": b23,
        "out_json": str(out_json), "out_md": str(out_md),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
