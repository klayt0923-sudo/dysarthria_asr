#!/usr/bin/env python3
"""Pure-CPU, read-only error dissection of the frozen Table 1 six-system archive.

Inputs are the original EXP001 four-system archive, the EXP003 V1/Ours extra
archive, the frozen manifest and recompute_6systems.json.  The script never
modifies predictions/manifest and writes only de-identified aggregates: no raw
text, no audio/drive paths and no real or anonymous speaker ids in the report.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.eval import dsr_metrics as M

SYSTEMS = ("B0", "B1", "B2", "B3", "V1", "W2")
RAW_SYSTEM = {"B0": "B0", "B1": "B1", "B2": "B2", "B3": "B3", "V1": "V1", "W2": "Ours"}
DETAIL = ("B2", "B3", "V1", "W2")
SEVERITIES = ("mild", "moderate", "severe", "profound")
PROMPT_CLASSES = [
    ("digit", "Digits"),
    ("command_word", "Computer Commands"),
    ("letter", "Radio Alphabet"),
    ("common_word", "Common Words"),
    ("uncommon_word", "Uncommon Words"),
]
DURATION_BUCKETS = [
    ("<2.0s", None, 2.0),
    ("2.0-3.5s", 2.0, 3.5),
    (">=3.5s", 3.5, None),
]
FOLD_COUNT = 15
TOTAL_ROWS = 68616
ROWS_PER_SYSTEM = 11436
ATOL = 1e-9
REAL_ID_RE = re.compile("".join(["\\b", "(?:", "C[FM]", "[0-9]{2}", "|", "[FM]", "[0-9]{2}", ")\\b"]))
BANNED = ("ref_text", "hyp_text", "ref_norm", "hyp_norm", "hyp_text_closed",
          "hyp_closed_norm", "spk_anon", "SPK_",
          "/" + "data" + "/", "/" + "home" + "/", "/" + "Users" + "/",
          "/" + "root" + "/", "/" + "tmp" + "/", "C:" + "\\")


def assert_close(value, reference, label, atol=ATOL):
    """Fail-closed numerical equality assertion used by the hard gate and tests."""
    if not (isinstance(value, (int, float)) and isinstance(reference, (int, float))):
        raise ValueError(f"{label}: non-numeric values")
    if not math.isfinite(float(value)) or not math.isfinite(float(reference)):
        raise ValueError(f"{label}: non-finite value")
    if abs(float(value) - float(reference)) > atol:
        raise ValueError(f"{label}: {value} != {reference} (atol={atol})")


def assert_clean(payload, label="report"):
    """Reject raw fields, host paths or speaker identifiers in committed reports."""
    for needle in BANNED:
        if needle in payload:
            raise ValueError(f"{label}: forbidden token {needle!r}")
    if REAL_ID_RE.search(payload):
        raise ValueError(f"{label}: real-speaker-id pattern detected")


def align_counts(ref, hyp):
    """Word-level Levenshtein backtrace -> (S, D, I)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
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
            uid = r["utt_id"]
            if uid in man:
                raise ValueError(f"duplicate manifest utterance: {uid}")
            man[uid] = {
                "dur_s": float(r["dur_s"]) if r.get("dur_s") not in (None, "") else None,
                "prompt_kind": r.get("prompt_kind", ""),
                "spk": r.get("spk_anon", ""),
                "severity": r.get("severity_band", ""),
                "cohort": r.get("cohort", ""),
            }
    return man


def load_archive(paths, manifest):
    rows = {s: [] for s in SYSTEMS}
    seen = set()
    n_raw = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                n_raw += 1
                raw_sys = r.get("system")
                if raw_sys not in RAW_SYSTEM.values():
                    raise ValueError(f"unexpected system {raw_sys!r}")
                label = next(k for k, v in RAW_SYSTEM.items() if v == raw_sys)
                uid = r["utt_id"]
                key = (label, r["fold_id"], uid)
                if key in seen:
                    raise ValueError(f"duplicate prediction row {key}")
                seen.add(key)
                if uid not in manifest:
                    raise ValueError(f"prediction utterance absent from manifest: {uid}")
                man = manifest[uid]
                if man["cohort"] != "dysarthric":
                    raise ValueError(f"non-patient row in Table 1 archive: {uid}")
                if r.get("cohort") != "dysarthric":
                    raise ValueError(f"non-patient prediction row: {uid}")
                if r.get("severity_band") != man["severity"] or r.get("prompt_kind") != man["prompt_kind"]:
                    raise ValueError(f"metadata drift for utterance: {uid}")
                if int(r.get("seed", -1)) != 42 or r.get("protocol_id") != "loso_15fold_v1_1":
                    raise ValueError(f"wrong seed/protocol for utterance: {uid}")
                rn = M.dsr_normalize(r["ref_text"])
                hn = M.dsr_normalize(r["hyp_text"])
                if rn != r.get("ref_norm") or hn != r.get("hyp_norm"):
                    raise ValueError(f"normalized text mismatch for utterance: {uid}")
                ew, nw = M.wer_counts(rn, hn)
                ec, nc = M.cer_counts(rn, hn)
                if (ew != int(r["edits_word"]) or nw != int(r["n_ref_words"]) or
                        ec != int(r["edits_char"]) or nc != int(r["n_ref_chars"])):
                    raise ValueError(f"cached edit mismatch for utterance: {uid}")
                ref, hyp = rn.split(), hn.split()
                S, D, I = align_counts(ref, hyp)
                if S + D + I != ew:
                    raise ValueError(f"S/D/I sum mismatch for utterance: {uid}")
                dur = man["dur_s"]
                if dur is None or not math.isfinite(dur) or dur < 0:
                    raise ValueError(f"missing duration for utterance: {uid}")
                rows[label].append({
                    "fold": r["fold_id"], "spk": man["spk"],
                    "severity": man["severity"], "prompt_kind": man["prompt_kind"],
                    "dur_s": dur, "ref_words": len(ref), "hyp_words": len(hyp),
                    "ref_chars": nc, "char_edits": ec,
                    "S": S, "D": D, "I": I, "word_edits": ew,
                    "exact": ew == 0, "empty": len(hyp) == 0,
                    "ins_any": I >= 1, "multi_ins": I >= 2,
                    "repeat3": has_repeat3(hyp),
                })
    return rows, n_raw


def agg(rows):
    if not rows:
        return {
            "n_utterances": 0, "n_speakers": 0, "ref_words": 0,
            "S": 0, "D": 0, "I": 0, "S_pp": 0.0, "D_pp": 0.0, "I_pp": 0.0,
            "wer_pooled": 0.0, "cer_pooled": 0.0,
            "macro_speaker_wer": 0.0, "macro_speaker_cer": 0.0,
            "exact_acc": 0.0, "empty_rate": 0.0, "multi_ins_rate": 0.0,
            "ins_any_rate": 0.0, "repeat_loop_rate": 0.0,
        }
    n = len(rows)
    ref_w = sum(r["ref_words"] for r in rows)
    ref_c = sum(r["ref_chars"] for r in rows)
    S = sum(r["S"] for r in rows)
    D = sum(r["D"] for r in rows)
    I = sum(r["I"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    by_spk = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        b = by_spk[r["spk"]]
        b[0] += r["word_edits"]; b[1] += r["ref_words"]
        b[2] += r["char_edits"]; b[3] += r["ref_chars"]
    spk_wer = [b[0] / max(1, b[1]) for b in by_spk.values()]
    spk_cer = [b[2] / max(1, b[3]) for b in by_spk.values()]
    return {
        "n_utterances": n, "n_speakers": len(by_spk), "ref_words": ref_w,
        "S": S, "D": D, "I": I,
        "S_pp": 100.0 * S / max(1, ref_w),
        "D_pp": 100.0 * D / max(1, ref_w),
        "I_pp": 100.0 * I / max(1, ref_w),
        "wer_pooled": (S + D + I) / max(1, ref_w),
        "cer_pooled": ce / max(1, ref_c),
        "macro_speaker_wer": statistics.mean(spk_wer),
        "macro_speaker_cer": statistics.mean(spk_cer),
        "exact_acc": sum(r["exact"] for r in rows) / n,
        "empty_rate": sum(r["empty"] for r in rows) / n,
        "multi_ins_rate": sum(r["multi_ins"] for r in rows) / n,
        "ins_any_rate": sum(r["ins_any"] for r in rows) / n,
        "repeat_loop_rate": sum(r["repeat3"] for r in rows) / n,
    }


def round_metrics(m):
    keys = ("S_pp", "D_pp", "I_pp")
    out = {}
    for k, v in m.items():
        if isinstance(v, float):
            out[k] = round(v, 4 if k in keys else 6)
        else:
            out[k] = v
    return out


def detail(by_sys):
    return {s: round_metrics(by_sys[s]) for s in DETAIL}


def comparison(by_sys):
    out = {}
    for metric in ("macro_speaker_wer", "wer_pooled"):
        b2, b3, v1, w2 = (by_sys[s][metric] for s in ("B2", "B3", "V1", "W2"))
        den = b2 - b3
        out[metric] = {
            "W2_minus_B2": round(w2 - b2, 6),
            "W2_minus_V1": round(w2 - v1, 6),
            "W2_minus_B3": round(w2 - b3, 6),
            "drop_vs_B2": round(b2 - w2, 6),
            "drop_vs_V1": round(v1 - w2, 6),
            "B2_minus_B3": round(den, 6),
            "gap_closing_B2_to_B3": round((b2 - w2) / den, 6) if abs(den) > 1e-12 else None,
        }
    return out


def group_table(rows_by_sys, predicate):
    by = {}
    for s in SYSTEMS:
        sub = [r for r in rows_by_sys[s] if predicate(r)]
        by[s] = agg(sub)
    n_utt = len([r for r in rows_by_sys[SYSTEMS[0]] if predicate(r)])
    return {
        "n_utt": n_utt,
        "systems": {
            s: {
                "speaker_macro": {"wer": round(by[s]["macro_speaker_wer"], 6),
                                  "cer": round(by[s]["macro_speaker_cer"], 6)},
                "pooled": {"wer": round(by[s]["wer_pooled"], 6),
                           "cer": round(by[s]["cer_pooled"], 6)},
            } for s in SYSTEMS
        },
        "detail": detail(by),
        "comparison": comparison(by),
    }


def validate(rows_by_sys, recompute, n_raw):
    errs = []
    if n_raw != TOTAL_ROWS:
        errs.append(f"archive rows {n_raw} != {TOTAL_ROWS}")
    for s in SYSTEMS:
        if len(rows_by_sys[s]) != ROWS_PER_SYSTEM:
            errs.append(f"{s} rows {len(rows_by_sys[s])} != {ROWS_PER_SYSTEM}")
    if recompute.get("status") != "PASS" or recompute.get("n_rows") != TOTAL_ROWS:
        errs.append("recompute_6systems.json not PASS/68616")
    folds = sorted(recompute.get("folds") or [])
    if len(folds) != FOLD_COUNT or folds != [f"fold_{i:02d}" for i in range(FOLD_COUNT)]:
        errs.append("recompute fold coverage != fold_00..fold_14")
    expected = recompute.get("expected_per_fold") or {}
    for f in folds:
        for s in SYSTEMS:
            raw = RAW_SYSTEM[s]
            rc_n = recompute["metrics"][raw]["per_fold"][f]["n_utterances"]
            got_n = len([r for r in rows_by_sys[s] if r["fold"] == f])
            if got_n != expected.get(f) or got_n != rc_n:
                errs.append(f"{s}/{f}: count {got_n} != expected {expected.get(f)}/{rc_n}")
    max_err = 0.0
    for s in SYSTEMS:
        raw = RAW_SYSTEM[s]
        m = agg(rows_by_sys[s])
        ref = recompute["metrics"][raw]
        for key, rc_key in (("wer_pooled", "pooled_wer"),
                            ("macro_speaker_wer", "macro_speaker_wer"),
                            ("macro_speaker_cer", "macro_speaker_cer")):
            try:
                assert_close(m[key], ref[rc_key], f"{s}.{key}")
            except ValueError as exc:
                errs.append(str(exc))
            max_err = max(max_err, abs(m[key] - ref[rc_key]))
        for f in folds:
            sub = [r for r in rows_by_sys[s] if r["fold"] == f]
            fm = agg(sub)
            for key, rc_key in (("macro_speaker_wer", "macro_speaker_wer"),
                                ("macro_speaker_cer", "macro_speaker_cer")):
                try:
                    assert_close(fm[key], ref["per_fold"][f][rc_key], f"{s}/{f}.{key}")
                except ValueError as exc:
                    errs.append(str(exc))
                max_err = max(max_err, abs(fm[key] - ref["per_fold"][f][rc_key]))
    if errs:
        raise ValueError("HARD CONSISTENCY FAIL: " + "; ".join(errs[:12]))
    return {"status": "PASS", "total_rows": n_raw,
            "rows_per_system": {s: len(rows_by_sys[s]) for s in SYSTEMS},
            "rows_per_fold": {f: len([r for r in rows_by_sys[SYSTEMS[0]] if r["fold"] == f]) for f in folds},
            "max_abs_error": max_err, "tolerance": ATOL,
            "metrics_checked": "pooled_wer, macro_speaker_wer, macro_speaker_cer (overall + 15 folds)"}


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def build_report(rows_by_sys, recompute):
    val = validate(rows_by_sys, recompute, sum(len(v) for v in rows_by_sys.values()))
    # 1) severity
    severity = {}
    for sev in SEVERITIES:
        g = group_table(rows_by_sys, lambda r, sev=sev: r["severity"] == sev)
        spk = sorted({r["spk"] for r in rows_by_sys[SYSTEMS[0]] if r["severity"] == sev})
        g["n_speakers"] = len(spk)
        severity[sev] = g
    # 2) prompt kinds
    prompt = {}
    for kind, label in PROMPT_CLASSES:
        g = group_table(rows_by_sys, lambda r, kind=kind: r["prompt_kind"] == kind)
        g["label"] = label
        prompt[kind] = g
    # 3) duration buckets (3 bins requested; <1.0s and 1.0-2.0s merged into <2.0s)
    duration = {}
    for label, lo, hi in DURATION_BUCKETS:
        pred = lambda r, lo=lo, hi=hi: ((lo is None or r["dur_s"] >= lo) and
                                       (hi is None or r["dur_s"] < hi))
        duration[label] = group_table(rows_by_sys, pred)
    # 4) per-fold anonymous speaker rows
    folds = []
    for f in sorted(recompute["folds"]):
        by = {s: agg([r for r in rows_by_sys[s] if r["fold"] == f]) for s in SYSTEMS}
        sev = next(r["severity"] for r in rows_by_sys[SYSTEMS[0]] if r["fold"] == f)
        n_utt = by[SYSTEMS[0]]["n_utterances"]
        w2 = by["W2"]["macro_speaker_wer"]
        folds.append({
            "fold": f, "severity": sev, "n_utt": n_utt,
            "wer": {s: round(by[s]["macro_speaker_wer"], 6) for s in SYSTEMS},
            "cer": {s: round(by[s]["macro_speaker_cer"], 6) for s in SYSTEMS},
            "W2_minus_B2": round(w2 - by["B2"]["macro_speaker_wer"], 6),
            "W2_minus_V1": round(w2 - by["V1"]["macro_speaker_wer"], 6),
            "W2_minus_B3": round(w2 - by["B3"]["macro_speaker_wer"], 6),
            "W2_beats_B3": w2 < by["B3"]["macro_speaker_wer"],
            "detail": detail(by),
        })
    beat = [{"fold": x["fold"], "severity": x["severity"],
             "W2_wer": x["wer"]["W2"], "B3_wer": x["wer"]["B3"]}
            for x in folds if x["W2_beats_B3"]]
    if len(beat) != 3:
        raise ValueError(f"expected exactly 3 W2<B3 folds, got {len(beat)}")
    focus_prompt = {}
    for key, kind in (("UW", "uncommon_word"), ("Radio", "letter")):
        g = prompt[kind]
        focus_prompt[key] = {"prompt_kind": kind, "label": g["label"], "n_utt": g["n_utt"],
                             "comparison": g["comparison"],
                             "W2": g["detail"]["W2"]}
    long_label = ">=3.5s"
    g = duration[long_label]
    focus_long = {
        "bucket": long_label, "n_utt": g["n_utt"],
        "systems": {s: {"I_pp": g["detail"][s]["I_pp"],
                        "empty_rate": g["detail"][s]["empty_rate"],
                        "multi_ins_rate": g["detail"][s]["multi_ins_rate"]} for s in DETAIL},
        "drop_I_pp_vs_B2": round(g["detail"]["B2"]["I_pp"] - g["detail"]["W2"]["I_pp"], 4),
        "drop_I_pp_vs_V1": round(g["detail"]["V1"]["I_pp"] - g["detail"]["W2"]["I_pp"], 4),
        "drop_I_pp_vs_B3": round(g["detail"]["B3"]["I_pp"] - g["detail"]["W2"]["I_pp"], 4),
        "drop_multi_ins_rate_vs_B2": round(g["detail"]["B2"]["multi_ins_rate"] - g["detail"]["W2"]["multi_ins_rate"], 6),
        "drop_multi_ins_rate_vs_V1": round(g["detail"]["V1"]["multi_ins_rate"] - g["detail"]["W2"]["multi_ins_rate"], 6),
    }
    return {
        "schema_version": "1.0",
        "report": "Table 1 six-system fine-grained error dissection (de-identified)",
        "validation": val,
        "definitions": {
            "systems": list(SYSTEMS),
            "S/D/I": "word-level Levenshtein backtrace on normalized text; pp = 100*count/total reference words",
            "speaker_macro_within_band": "unweighted mean of per-speaker WER/CER within the slice",
            "pooled": "sum(errors)/sum(reference units) within the slice",
            "exact_acc": "fraction of utterances with zero word edits",
            "empty_rate": "fraction of utterances with empty hypothesis",
            "multi_ins_rate": "P(I>=2) per utterance",
            "gap_closing_B2_to_B3": "(B2-W2)/(B2-B3); >1 means W2 beats B3 on that slice",
            "duration_buckets": "manifest dur_s: <2.0s, 2.0-3.5s, >=3.5s",
            "folds": "fold_00..fold_14 are anonymous LOSO test-speaker labels; no speaker ids retained",
        },
        "severity": severity,
        "prompt_kind": prompt,
        "duration_buckets": duration,
        "focus": {"prompt": focus_prompt, "long_audio_insertion": focus_long},
        "folds": folds,
        "w2_beats_b3": {"count": len(beat), "folds": beat},
    }


def markdown(report):
    L = []
    L.append("# Table 1 six-system fine-grained error dissection (de-identified)\n")
    v = report["validation"]
    L.append(f"- validation: **{v['status']}**; rows **{v['total_rows']}**; per-system **{ROWS_PER_SYSTEM}**; "
             f"max absolute metric error **{v['max_abs_error']:.3e}** (tolerance {v['tolerance']:.0e}).\n")
    L.append("- systems: B0/B1/B2/B3/V1/Ours(W2); rows are 15-fold patient test speech (11,436 utterances). "
             "No raw text, audio path or speaker id is included.\n")
    def sys_six(row):
        return " / ".join(f"{fmt(row[s]['speaker_macro']['wer'])}/{fmt(row[s]['speaker_macro']['cer'])}" for s in SYSTEMS)
    L.append("## 1) Severity strata\n")
    L.append("| severity | n_utt | n_speakers | six systems macro WER/CER (B0/B1/B2/B3/V1/W2) |")
    L.append("|---|---:|---:|---|")
    for sev in SEVERITIES:
        g = report["severity"][sev]
        L.append(f"| {sev} | {g['n_utt']} | {g['n_speakers']} | {sys_six(g['systems'])} |")
    L.append("")
    L.append("| severity | six systems pooled WER/CER (B0/B1/B2/B3/V1/W2) |")
    L.append("|---|---|")
    for sev in SEVERITIES:
        g = report["severity"][sev]
        cell = " / ".join(f"{fmt(g['systems'][s]['pooled']['wer'])}/{fmt(g['systems'][s]['pooled']['cer'])}" for s in SYSTEMS)
        L.append(f"| {sev} | {cell} |")
    L.append("")
    L.append("| severity | arm | S_pp | D_pp | I_pp | exact% | empty% | multi_ins% |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sev in SEVERITIES:
        g = report["severity"][sev]
        for s in DETAIL:
            d = g["detail"][s]
            L.append(f"| {sev} | {s} | {fmt(d['S_pp'],2)} | {fmt(d['D_pp'],2)} | {fmt(d['I_pp'],2)} | "
                     f"{fmt(100*d['exact_acc'],2)} | {fmt(100*d['empty_rate'],2)} | {fmt(100*d['multi_ins_rate'],2)} |")
    L.append("")
    L.append("| severity | W2−B2 macro/pooled | W2−V1 macro/pooled | B2→B3 gap closing macro/pooled | W2<B3 |")
    L.append("|---|---:|---:|---:|---|")
    for sev in SEVERITIES:
        c = report["severity"][sev]["comparison"]
        L.append(f"| {sev} | {fmt(c['macro_speaker_wer']['W2_minus_B2'])} / {fmt(c['wer_pooled']['W2_minus_B2'])} | "
                 f"{fmt(c['macro_speaker_wer']['W2_minus_V1'])} / {fmt(c['wer_pooled']['W2_minus_V1'])} | "
                 f"{fmt(100*c['macro_speaker_wer']['gap_closing_B2_to_B3'],1)}% / "
                 f"{fmt(100*c['wer_pooled']['gap_closing_B2_to_B3'],1)}% | "
                 f"{'YES' if c['macro_speaker_wer']['W2_minus_B3'] < 0 else 'no'} |")
    L.append("\n## 2) Prompt-kind strata\n")
    L.append("| prompt_kind | label | n_utt | six systems pooled WER/CER |")
    L.append("|---|---|---:|---|")
    for kind, label in PROMPT_CLASSES:
        g = report["prompt_kind"][kind]
        cell = " / ".join(f"{fmt(g['systems'][s]['pooled']['wer'])}/{fmt(g['systems'][s]['pooled']['cer'])}" for s in SYSTEMS)
        L.append(f"| {kind} | {label} | {g['n_utt']} | {cell} |")
    L.append("")
    L.append("| prompt_kind | six systems speaker_macro WER/CER |")
    L.append("|---|---|")
    for kind, label in PROMPT_CLASSES:
        g = report["prompt_kind"][kind]
        cell = " / ".join(f"{fmt(g['systems'][s]['speaker_macro']['wer'])}/{fmt(g['systems'][s]['speaker_macro']['cer'])}" for s in SYSTEMS)
        L.append(f"| {kind} | {cell} |")
    L.append("")
    L.append("| prompt_kind | arm | S_pp | D_pp | I_pp |")
    L.append("|---|---|---:|---:|---:|")
    for kind, label in PROMPT_CLASSES:
        g = report["prompt_kind"][kind]
        for s in DETAIL:
            d = g["detail"][s]
            L.append(f"| {kind} | {s} | {fmt(d['S_pp'],2)} | {fmt(d['D_pp'],2)} | {fmt(d['I_pp'],2)} |")
    L.append("")
    L.append("| focus | n_utt | W2−B2 pool/macro | W2−V1 pool/macro | gap closing pool/macro |")
    L.append("|---|---:|---:|---:|---:|")
    for key, item in report["focus"]["prompt"].items():
        c = item["comparison"]
        L.append(f"| {key} | {item['n_utt']} | {fmt(c['wer_pooled']['W2_minus_B2'])} / {fmt(c['macro_speaker_wer']['W2_minus_B2'])} | "
                 f"{fmt(c['wer_pooled']['W2_minus_V1'])} / {fmt(c['macro_speaker_wer']['W2_minus_V1'])} | "
                 f"{fmt(100*c['wer_pooled']['gap_closing_B2_to_B3'],1)}% / "
                 f"{fmt(100*c['macro_speaker_wer']['gap_closing_B2_to_B3'],1)}% |")
    L.append("\n## 3) Duration buckets\n")
    L.append("| duration | n_utt | six systems pooled WER/CER |")
    L.append("|---|---:|---|")
    for label, _, _ in DURATION_BUCKETS:
        g = report["duration_buckets"][label]
        cell = " / ".join(f"{fmt(g['systems'][s]['pooled']['wer'])}/{fmt(g['systems'][s]['pooled']['cer'])}" for s in SYSTEMS)
        L.append(f"| {label} | {g['n_utt']} | {cell} |")
    L.append("")
    L.append("| duration | arm | S_pp | D_pp | I_pp | empty% | multi_ins% |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for label, _, _ in DURATION_BUCKETS:
        g = report["duration_buckets"][label]
        for s in DETAIL:
            d = g["detail"][s]
            L.append(f"| {label} | {s} | {fmt(d['S_pp'],2)} | {fmt(d['D_pp'],2)} | {fmt(d['I_pp'],2)} | "
                     f"{fmt(100*d['empty_rate'],2)} | {fmt(100*d['multi_ins_rate'],2)} |")
    f = report["focus"]["long_audio_insertion"]
    L.append(f"\n- Long-audio focus (`>=3.5s`, n={f['n_utt']}): W2 I_pp drop vs B2/V1/B3 = "
             f"**{fmt(f['drop_I_pp_vs_B2'],2)} / {fmt(f['drop_I_pp_vs_V1'],2)} / {fmt(f['drop_I_pp_vs_B3'],2)} pp**; "
             f"W2 multi_ins% drop vs B2/V1 = **{fmt(100*f['drop_multi_ins_rate_vs_B2'],2)} / {fmt(100*f['drop_multi_ins_rate_vs_V1'],2)} pp**.\n")
    L.append("## 4) 15-fold anonymous speaker details\n")
    L.append("| fold | severity | n_utt | six systems WER/CER (B0/B1/B2/B3/V1/W2) | W2−B2 | W2−V1 | W2−B3 |")
    L.append("|---|---|---:|---|---:|---:|---:|")
    for x in report["folds"]:
        cell = " / ".join(f"{fmt(x['wer'][s])}/{fmt(x['cer'][s])}" for s in SYSTEMS)
        L.append(f"| {x['fold']} | {x['severity']} | {x['n_utt']} | {cell} | "
                 f"{fmt(x['W2_minus_B2'])} | {fmt(x['W2_minus_V1'])} | {fmt(x['W2_minus_B3'])} |")
    L.append("")
    L.append("| fold | severity | B2 S/D/I pp | B3 S/D/I pp | V1 S/D/I pp | W2 S/D/I pp | W2<B3 |")
    L.append("|---|---|---|---|---|---|---|")
    for x in report["folds"]:
        def sdi(s):
            d = x["detail"][s]
            return f"{fmt(d['S_pp'],2)}/{fmt(d['D_pp'],2)}/{fmt(d['I_pp'],2)}"
        L.append(f"| {x['fold']} | {x['severity']} | {sdi('B2')} | {sdi('B3')} | {sdi('V1')} | {sdi('W2')} | "
                 f"{'YES' if x['W2_beats_B3'] else 'no'} |")
    L.append("\nW2 beats B3 on **" + str(report["w2_beats_b3"]["count"]) + " folds**: " +
             ", ".join(f"{x['fold']} ({x['severity']})" for x in report["w2_beats_b3"]["folds"]) + ".\n")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-preds", type=Path, required=True)
    ap.add_argument("--extra-preds", type=Path, required=True)
    ap.add_argument("--recompute", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    man = load_manifest(a.manifest)
    rows, n_raw = load_archive([a.old_preds, a.extra_preds], man)
    rc = json.loads(a.recompute.read_text(encoding="utf-8"))
    report = build_report(rows, rc)
    js = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    md = markdown(report)
    assert_clean(js, "json")
    assert_clean(md, "md")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "table1_error_dissection.json").write_text(js, encoding="utf-8")
    (a.out_dir / "table1_error_dissection.md").write_text(md, encoding="utf-8")
    print(f"PASS rows={n_raw} max_abs_error={report['validation']['max_abs_error']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
