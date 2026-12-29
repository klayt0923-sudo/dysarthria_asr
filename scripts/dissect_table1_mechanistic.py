#!/usr/bin/env python3
"""Pure-CPU mechanistic follow-up for the frozen Table 1 six-system archive.

Adds V1/W2 paired correction matrices, duration/word-class/speaker controls,
11-speaker dev sensitivity and a unified provenance JSON for all eight Table 3
variants.  The original archives and Table 3 report are never modified and no
raw text, audio path or speaker identifier is written.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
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
PROMPT_CLASSES = [("digit", "Digits"), ("command_word", "Computer Commands"),
                  ("letter", "Radio Alphabet"), ("common_word", "Common Words"),
                  ("uncommon_word", "Uncommon Words")]
DURATIONS = ("<2.0s", "2.0-3.5s", ">=3.5s")
LONG = ">=3.5s"
SHORT_CUT = 3.5
TOTAL_ROWS, ROWS_PER_SYSTEM, FOLD_COUNT, ATOL = 68616, 11436, 15, 1e-9
EXCLUDED_11 = ("fold_04", "fold_05", "fold_12", "fold_14")
REAL_ID_RE = __import__("re").compile("".join(["\\b", "(?:", "C[FM]", "[0-9]{2}", "|", "[FM]", "[0-9]{2}", ")\\b"]))
BANNED = ("ref_text", "hyp_text", "ref_norm", "hyp_norm", "hyp_text_closed",
          "hyp_closed_norm", "spk_anon", "SPK_", "/" + "data" + "/",
          "/" + "home" + "/", "/" + "Users" + "/", "/" + "root" + "/",
          "/" + "tmp" + "/", "C:" + "\\")


def assert_close(value, reference, label, atol=ATOL):
    if not (isinstance(value, (int, float)) and isinstance(reference, (int, float))):
        raise ValueError(f"{label}: non-numeric values")
    if not math.isfinite(float(value)) or not math.isfinite(float(reference)):
        raise ValueError(f"{label}: non-finite value")
    if abs(float(value) - float(reference)) > atol:
        raise ValueError(f"{label}: {value} != {reference}")


def assert_clean(payload, label="report"):
    for needle in BANNED:
        if needle in payload:
            raise ValueError(f"{label}: forbidden token {needle!r}")
    if REAL_ID_RE.search(payload):
        raise ValueError(f"{label}: real-speaker-id pattern detected")


def align_counts(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if (i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1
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
            man[uid] = {"dur_s": float(r["dur_s"]) if r.get("dur_s") not in (None, "") else None,
                        "prompt_kind": r.get("prompt_kind", ""), "spk": r.get("spk_anon", ""),
                        "severity": r.get("severity_band", ""), "cohort": r.get("cohort", "")}
    return man


def load_archive(paths, manifest):
    rows = {s: [] for s in SYSTEMS}
    seen = set(); n_raw = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line); n_raw += 1
                raw = r.get("system")
                if raw not in RAW_SYSTEM.values():
                    raise ValueError(f"unexpected system {raw!r}")
                label = next(k for k, v in RAW_SYSTEM.items() if v == raw)
                uid = r["utt_id"]; key = (label, r["fold_id"], uid)
                if key in seen:
                    raise ValueError(f"duplicate prediction row {key}")
                seen.add(key)
                if uid not in manifest:
                    raise ValueError(f"prediction utterance absent from manifest: {uid}")
                man = manifest[uid]
                if man["cohort"] != "dysarthric" or r.get("cohort") != "dysarthric":
                    raise ValueError(f"non-patient row: {uid}")
                if r.get("severity_band") != man["severity"] or r.get("prompt_kind") != man["prompt_kind"]:
                    raise ValueError(f"metadata drift: {uid}")
                if int(r.get("seed", -1)) != 42 or r.get("protocol_id") != "loso_15fold_v1_1":
                    raise ValueError(f"wrong seed/protocol: {uid}")
                rn = M.dsr_normalize(r["ref_text"]); hn = M.dsr_normalize(r["hyp_text"])
                if rn != r.get("ref_norm") or hn != r.get("hyp_norm"):
                    raise ValueError(f"normalized text mismatch: {uid}")
                ew, nw = M.wer_counts(rn, hn); ec, nc = M.cer_counts(rn, hn)
                if (ew != int(r["edits_word"]) or nw != int(r["n_ref_words"]) or
                        ec != int(r["edits_char"]) or nc != int(r["n_ref_chars"])):
                    raise ValueError(f"cached edit mismatch: {uid}")
                ref, hyp = rn.split(), hn.split()
                S, D, I = align_counts(ref, hyp)
                if S + D + I != ew:
                    raise ValueError(f"S/D/I sum mismatch: {uid}")
                dur = man["dur_s"]
                if dur is None or not math.isfinite(dur) or dur < 0:
                    raise ValueError(f"missing duration: {uid}")
                rows[label].append({
                    "utt_id": uid, "fold": r["fold_id"], "spk": man["spk"],
                    "severity": man["severity"], "prompt_kind": man["prompt_kind"],
                    "dur_s": dur, "ref_words": len(ref), "hyp_words": len(hyp),
                    "hyp_chars": len([c for c in hn if not c.isspace()]),
                    "ref_chars": nc, "char_edits": ec, "S": S, "D": D, "I": I,
                    "word_edits": ew, "exact": ew == 0, "empty": len(hyp) == 0,
                    "ins_any": I >= 1, "multi_ins": I >= 2, "repeat3": has_repeat3(hyp),
                })
    return rows, n_raw


def agg(rows):
    if not rows:
        return {"n_utterances": 0, "n_speakers": 0, "ref_words": 0, "ref_chars": 0,
                "S": 0, "D": 0, "I": 0, "char_edits": 0,
                "S_pp": 0.0, "D_pp": 0.0, "I_pp": 0.0, "wer_pooled": 0.0,
                "cer_pooled": 0.0, "macro_speaker_wer": 0.0,
                "macro_speaker_cer": 0.0, "exact_acc": 0.0, "empty_rate": 0.0,
                "multi_ins_rate": 0.0, "multi_ins": 0}
    n = len(rows)
    rw = sum(r["ref_words"] for r in rows); rc = sum(r["ref_chars"] for r in rows)
    S = sum(r["S"] for r in rows); D = sum(r["D"] for r in rows); I = sum(r["I"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    by = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        b = by[r["spk"]]; b[0] += r["word_edits"]; b[1] += r["ref_words"]
        b[2] += r["char_edits"]; b[3] += r["ref_chars"]
    return {"n_utterances": n, "n_speakers": len(by), "ref_words": rw, "ref_chars": rc,
            "S": S, "D": D, "I": I, "char_edits": ce,
            "S_pp": 100.0 * S / max(1, rw), "D_pp": 100.0 * D / max(1, rw),
            "I_pp": 100.0 * I / max(1, rw), "wer_pooled": (S + D + I) / max(1, rw),
            "cer_pooled": ce / max(1, rc),
            "macro_speaker_wer": statistics.mean(b[0] / max(1, b[1]) for b in by.values()),
            "macro_speaker_cer": statistics.mean(b[2] / max(1, b[3]) for b in by.values()),
            "exact_acc": sum(r["exact"] for r in rows) / n,
            "empty_rate": sum(r["empty"] for r in rows) / n,
            "multi_ins_rate": sum(r["multi_ins"] for r in rows) / n,
            "multi_ins": sum(r["multi_ins"] for r in rows)}


def raw_stats(rows):
    m = agg(rows)
    return {"n_utt": m["n_utterances"], "ref_words": m["ref_words"],
            "S": m["S"], "D": m["D"], "I": m["I"],
            "char_edits": m["char_edits"], "multi_ins": m["multi_ins"],
            "WER": round(m["wer_pooled"], 6),
            "WER_speaker_macro": round(m["macro_speaker_wer"], 6),
            "I_pp": round(m["I_pp"], 4), "low_sample": m["n_utterances"] < 20}


def rnd(m):
    return {k: (round(v, 4) if k in ("S_pp", "D_pp", "I_pp") else
                (round(v, 6) if isinstance(v, float) else v)) for k, v in m.items()}


def validate_core(rows_by_sys, recompute, n_raw):
    errs = []
    if n_raw != TOTAL_ROWS:
        errs.append(f"rows {n_raw} != {TOTAL_ROWS}")
    for s in SYSTEMS:
        if len(rows_by_sys[s]) != ROWS_PER_SYSTEM:
            errs.append(f"{s} rows {len(rows_by_sys[s])} != {ROWS_PER_SYSTEM}")
    if recompute.get("status") != "PASS" or recompute.get("n_rows") != TOTAL_ROWS:
        errs.append("recompute not PASS/68616")
    folds = sorted(recompute.get("folds") or [])
    if len(folds) != FOLD_COUNT or folds != [f"fold_{i:02d}" for i in range(FOLD_COUNT)]:
        errs.append("fold coverage mismatch")
    expected = recompute.get("expected_per_fold") or {}
    max_err = 0.0
    for s in SYSTEMS:
        raw = RAW_SYSTEM[s]; m = agg(rows_by_sys[s]); ref = recompute["metrics"][raw]
        for k, rk in (("wer_pooled", "pooled_wer"), ("macro_speaker_wer", "macro_speaker_wer"),
                      ("macro_speaker_cer", "macro_speaker_cer")):
            try:
                assert_close(m[k], ref[rk], f"{s}.{k}")
            except ValueError as exc:
                errs.append(str(exc))
            max_err = max(max_err, abs(m[k] - ref[rk]))
        for f in folds:
            sub = [r for r in rows_by_sys[s] if r["fold"] == f]
            got = len(sub); exp = expected.get(f)
            rc_n = ref["per_fold"][f]["n_utterances"]
            if got != exp or got != rc_n:
                errs.append(f"{s}/{f}: {got} != {exp}/{rc_n}")
            fm = agg(sub)
            for k, rk in (("macro_speaker_wer", "macro_speaker_wer"),
                          ("macro_speaker_cer", "macro_speaker_cer")):
                try:
                    assert_close(fm[k], ref["per_fold"][f][rk], f"{s}/{f}.{k}")
                except ValueError as exc:
                    errs.append(str(exc))
                max_err = max(max_err, abs(fm[k] - ref["per_fold"][f][rk]))
    if errs:
        raise ValueError("HARD CONSISTENCY FAIL: " + "; ".join(errs[:12]))
    return {"status": "PASS", "total_rows": n_raw,
            "rows_per_system": {s: len(rows_by_sys[s]) for s in SYSTEMS},
            "rows_per_fold": {f: len([r for r in rows_by_sys[SYSTEMS[0]] if r["fold"] == f]) for f in folds},
            "max_abs_error": max_err, "tolerance": ATOL}


def matrix_group(rows_by_sys, predicate):
    r1 = {r["utt_id"]: r for r in rows_by_sys["V1"] if predicate(r)}
    r2 = {r["utt_id"]: r for r in rows_by_sys["W2"] if predicate(r)}
    if set(r1) != set(r2):
        raise ValueError("V1/W2 utterance sets differ")
    uids = sorted(r1)
    quad = {"both_exact": 0, "W2_only_exact": 0, "V1_only_exact": 0, "both_wrong": 0}
    subsets = {k: [] for k in quad}
    for u in uids:
        a, b = r1[u]["exact"], r2[u]["exact"]
        k = "both_exact" if (a and b) else ("W2_only_exact" if b else ("V1_only_exact" if a else "both_wrong"))
        quad[k] += 1; subsets[k].append((r1[u], r2[u]))
    def focus(seq):
        if not seq:
            return {"n": 0, "V1": {}, "W2": {}, "delta": {}}
        out = {"n": len(seq), "V1": {}, "W2": {}, "delta": {}}
        for key in ("char_edits", "hyp_words", "hyp_chars", "word_edits"):
            v1 = statistics.mean(a[key] for a, _ in seq)
            w2 = statistics.mean(b[key] for _, b in seq)
            out["V1"][key] = round(v1, 6); out["W2"][key] = round(w2, 6)
            out["delta"][key] = round(w2 - v1, 6)
        return out
    n = len(uids)
    return {"n_utt": n, "counts": quad,
            "percent": {k: round(100.0 * v / max(1, n), 4) for k, v in quad.items()},
            "focus": {k: focus(subsets[k]) for k in ("both_wrong", "V1_only_exact")}}


def paired_stats(w2, comp):
    diffs = [a - b for a, b in zip(w2, comp)]
    n = len(diffs)
    wins = sum(d < 0 for d in diffs); ties = sum(d == 0 for d in diffs)
    p = 1.0; stat = None
    try:
        from scipy.stats import wilcoxon
        if any(abs(d) > 1e-15 for d in diffs):
            w = wilcoxon(w2, comp, alternative="two-sided", zero_method="wilcox")
            p = float(w.pvalue); stat = float(w.statistic)
    except Exception:
        p = float("nan")
    try:
        import numpy as np
        rng = np.random.default_rng(2000)
        arr = np.asarray(diffs, dtype=float)
        idx = rng.integers(0, n, size=(50000, n))
        means = arr[idx].mean(axis=1)
        ci = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    except Exception:
        ci = [None, None]
    return {"n": n, "mean_diff": round(statistics.mean(diffs), 6), "delta_pp": round(100 * statistics.mean(diffs), 4),
            "wins": wins, "ties": ties, "losses": n - wins - ties,
            "wilcoxon_stat": None if stat is None else round(stat, 6),
            "p_two_sided": None if not math.isfinite(p) else round(p, 8),
            "bootstrap_ci95": [None if x is None else round(x, 6) for x in ci],
            "bootstrap_n": 50000, "bootstrap_seed": 2000}


def holm(ps):
    out = [None] * len(ps); prev = 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda j: (ps[j] if math.isfinite(ps[j]) else 1.0))):
        q = min(1.0, max(prev, (len(ps) - rank) * (ps[i] if math.isfinite(ps[i]) else 1.0)))
        out[i] = q; prev = q
    return out


def sensitivity(rows_by_sys, excluded, label):
    folds = sorted({r["fold"] for r in rows_by_sys[SYSTEMS[0]]})
    inc = [f for f in folds if f not in excluded]
    rates = {}
    for s in SYSTEMS:
        rates[s] = {}
        for f in folds:
            m = agg([r for r in rows_by_sys[s] if r["fold"] == f])
            rates[s][f] = {"wer": m["macro_speaker_wer"], "cer": m["macro_speaker_cer"]}
    out = {"label": label, "n_speakers": len(inc), "included_folds": inc,
           "excluded_folds": list(excluded), "comparisons": {}}
    comps = ["B0", "B1", "B2", "B3", "V1"]
    for metric in ("wer", "cer"):
        rows = []
        for c in comps:
            st = paired_stats([rates["W2"][f][metric] for f in inc],
                              [rates[c][f][metric] for f in inc])
            st["comparator"] = c
            rows.append(st)
        qs = holm([r["p_two_sided"] if r["p_two_sided"] is not None else float("nan") for r in rows])
        for r, q in zip(rows, qs):
            r["p_holm"] = None if q is None else round(q, 8)
        out["comparisons"][metric] = rows
    return out


def duration_label(d):
    return "<2.0s" if d < 2.0 else ("2.0-3.5s" if d < 3.5 else ">=3.5s")


def cross_cells(rows_by_sys, outer, outer_values):
    cells = []
    for ov in outer_values:
        for dur in DURATIONS:
            sub = {s: [r for r in rows_by_sys[s]
                       if r[outer] == ov and duration_label(r["dur_s"]) == dur] for s in DETAIL}
            n = len(sub["V1"])
            cell = {"outer": ov, "duration": dur, "n_utt": n, "low_sample": n < 20, "systems": {}}
            for s in DETAIL:
                cell["systems"][s] = raw_stats(sub[s])
            cells.append(cell)
    return cells


def within_speaker(rows_by_sys):
    # Each fold is one anonymous speaker; internal speaker key is used only for pairing.
    folds = {}
    for s in DETAIL:
        for r in rows_by_sys[s]:
            folds.setdefault(r["fold"], set()).add(r["spk"])
    folds = sorted(folds)
    by_fold = []
    summary = {"short_definition": "<3.5s", "long_definition": ">=3.5s",
               "short": {}, "long": {}, "paired_long_minus_short": {},
               "long_w2_minus_baseline": {}, "by_severity": {}}

    def add_counts(dst, rows):
        m = raw_stats(rows)
        dst.setdefault("n_utt", 0); dst["n_utt"] += m["n_utt"]
        dst.setdefault("ref_words", 0); dst["ref_words"] += m["ref_words"]
        for k in ("S", "D", "I", "char_edits", "multi_ins"):
            dst.setdefault(k, 0); dst[k] += m[k]
        # recompute WER/I_pp after aggregating below by caller

    for s in DETAIL:
        summary["short"][s] = {"n_utt": 0, "ref_words": 0, "S": 0, "D": 0, "I": 0,
                               "char_edits": 0, "multi_ins": 0, "low_sample": False}
        summary["long"][s] = {"n_utt": 0, "ref_words": 0, "S": 0, "D": 0, "I": 0,
                              "char_edits": 0, "multi_ins": 0, "low_sample": False}
    pair = {s: {"long_wer": [], "short_wer": [], "long_I_pp": [], "short_I_pp": []} for s in DETAIL}
    long_vs = {c: [] for c in ("B2", "B3", "V1")}
    sev_summary = {}
    for f in folds:
        sev = sorted({r["severity"] for r in rows_by_sys[DETAIL[0]] if r["fold"] == f})[0]
        entry = {"fold": f, "severity": sev, "n_utt": len([r for r in rows_by_sys[DETAIL[0]] if r["fold"] == f]),
                 "systems": {}}
        if sev not in sev_summary:
            sev_summary[sev] = {"short": {}, "long": {}, "paired_long_minus_short": {}}
            for s in DETAIL:
                sev_summary[sev]["short"][s] = {"n_utt": 0, "ref_words": 0, "S": 0, "D": 0, "I": 0,
                                                "char_edits": 0, "multi_ins": 0}
                sev_summary[sev]["long"][s] = {"n_utt": 0, "ref_words": 0, "S": 0, "D": 0, "I": 0,
                                               "char_edits": 0, "multi_ins": 0}
        for s in DETAIL:
            short = [r for r in rows_by_sys[s] if r["fold"] == f and r["dur_s"] < SHORT_CUT]
            long = [r for r in rows_by_sys[s] if r["fold"] == f and r["dur_s"] >= SHORT_CUT]
            sm, lm = raw_stats(short), raw_stats(long)
            entry["systems"][s] = {"short": sm, "long": lm}
            for k in ("n_utt", "ref_words", "S", "D", "I", "char_edits", "multi_ins"):
                summary["short"][s][k] += sm[k]
                summary["long"][s][k] += lm[k]
                sev_summary[sev]["short"][s][k] += sm[k]
                sev_summary[sev]["long"][s][k] += lm[k]
            pair[s]["short_wer"].append(sm["WER"]); pair[s]["long_wer"].append(lm["WER"])
            pair[s]["short_I_pp"].append(sm["I_pp"]); pair[s]["long_I_pp"].append(lm["I_pp"])
        for c in ("B2", "B3", "V1"):
            lw = entry["systems"]["W2"]["long"]["I_pp"]
            lc = entry["systems"][c]["long"]["I_pp"]
            long_vs[c].append(lw - lc)
        by_fold.append(entry)
    for s in DETAIL:
        for dur in ("short", "long"):
            st = summary[dur][s]
            st["WER"] = round((st["S"] + st["D"] + st["I"]) / max(1, st["ref_words"]), 6)
            st["I_pp"] = round(100.0 * st["I"] / max(1, st["ref_words"]), 4)
            st["low_sample"] = st["n_utt"] < 20
        diffs_i = [b - a for a, b in zip(pair[s]["short_I_pp"], pair[s]["long_I_pp"])]
        diffs_w = [b - a for a, b in zip(pair[s]["short_wer"], pair[s]["long_wer"])]
        summary["paired_long_minus_short"][s] = {
            "n_speakers": len(diffs_i),
            "mean_I_pp": round(statistics.mean(diffs_i), 4),
            "wins_I_pp": sum(d < 0 for d in diffs_i),
            "mean_WER": round(statistics.mean(diffs_w), 6),
            "wins_WER": sum(d < 0 for d in diffs_w),
        }
    for c in ("B2", "B3", "V1"):
        diffs = long_vs[c]
        summary["long_w2_minus_baseline"][c] = {
            "n_speakers": len(diffs), "mean_I_pp_diff": round(statistics.mean(diffs), 4),
            "minus_counts": sum(d < 0 for d in diffs), "plus_counts": sum(d > 0 for d in diffs),
            "tie_counts": sum(abs(d) < 1e-12 for d in diffs)}
    for sev, block in sev_summary.items():
        for dur in ("short", "long"):
            for s in DETAIL:
                st = block[dur][s]
                st["WER"] = round((st["S"] + st["D"] + st["I"]) / max(1, st["ref_words"]), 6)
                st["I_pp"] = round(100.0 * st["I"] / max(1, st["ref_words"]), 4)
        for s in DETAIL:
            short_l = [x["systems"][s]["short"]["I_pp"] for x in by_fold
                       if x["severity"] == sev]
            long_l = [x["systems"][s]["long"]["I_pp"] for x in by_fold
                      if x["severity"] == sev]
            block["paired_long_minus_short"][s] = {
                "mean_I_pp": round(statistics.mean([b - a for a, b in zip(short_l, long_l)]), 4),
                "n_speakers": len(short_l)}
    summary["by_fold"] = by_fold
    summary["by_severity"] = sev_summary
    return summary


def table3_full(reports_dir, diag_root, units_root):
    reports = Path(reports_dir)
    t3 = json.loads((reports / "table3_w2_ablation_2fold.json").read_text(encoding="utf-8"))
    loc = json.loads((reports / "localization_surgery.json").read_text(encoding="utf-8"))
    wb = json.loads((reports / "wallbreakers_2fold.json").read_text(encoding="utf-8"))
    wc = json.loads((reports / "w2_core_ablation_2fold.json").read_text(encoding="utf-8"))
    order = ["V1_p8", "W1", "W2_core", "W2", "W2_no_dora", "W2_no_pissa", "W2_no_proj", "W2_no_conv_ln"]
    deltas = ["0.0", "3.0", "4.0", "5.0"]
    out = {"schema_version": "1.0", "report": "Table 3 full 8-variant S/D/I/exact/empty/multi fields",
           "variant_order": order, "delta_order": deltas, "variants": {}}
    max_err = 0.0
    for vn in order:
        if vn == "V1_p8":
            src, trainable = "localization_surgery.json", 3244032
        elif vn in ("W1", "W2"):
            src, trainable = "wallbreakers_2fold.json", 4279680 if vn == "W1" else 4482432
        elif vn == "W2_core":
            src, trainable = "w2_core_ablation_2fold.json", 3446784
        else:
            src, trainable = "diag/*.json + units/*/d1_report.json", t3["trainable_params"][vn]
        block = {"trainable": trainable, "source": src, "delta": {}}
        for d in deltas:
            if vn == "V1_p8":
                e = loc["tables_by_delta"][d][vn]; p = e["patient"]; c = e["control"]
                row = {"patient_wer": e["patient_macro_wer"], "patient_cer": e["patient_macro_cer"],
                       "control_wer": e["control_macro_wer"], "control_cer": e["control_macro_cer"],
                       "S_pp": p["S_pp"], "D_pp": p["D_pp"], "I_pp": p["I_pp"],
                       "exact_acc": p["exact_acc"], "empty_rate": p["empty_rate"],
                       "multi_ins_rate": p["multi_ins_rate"]}
            elif vn in ("W1", "W2"):
                e = wb["tables_by_delta"][d][vn]; p = e["patient"]; c = e["control"]
                row = {"patient_wer": e["patient_macro_wer"], "patient_cer": e["patient_macro_cer"],
                       "control_wer": e["control_macro_wer"], "control_cer": e["control_macro_cer"],
                       "S_pp": p["S_pp"], "D_pp": p["D_pp"], "I_pp": p["I_pp"],
                       "exact_acc": p["exact_acc"], "empty_rate": p["empty_rate"],
                       "multi_ins_rate": p["multi_ins_rate"]}
            elif vn == "W2_core":
                e = wc["raw_fold_mean"][d]
                row = {"patient_wer": e["patient_wer"], "patient_cer": e["patient_cer"],
                       "control_wer": e["control_wer"], "control_cer": None,
                       "S_pp": e["patient_S_pp"], "D_pp": e["patient_D_pp"], "I_pp": e["patient_I_pp"],
                       "exact_acc": e["patient_exact"], "empty_rate": e["patient_empty"],
                       "multi_ins_rate": e["patient_multi_ins"]}
            else:
                vals = {k: [] for k in ("patient_wer", "patient_cer", "control_wer", "control_cer",
                                        "S_pp", "D_pp", "I_pp", "exact_acc", "empty_rate", "multi_ins_rate")}
                for f in ("fold_05", "fold_08"):
                    dg = json.loads((Path(diag_root) / f"{f}__{vn}.json").read_text(encoding="utf-8"))
                    e = next(x for x in dg["eos_sweep"] if float(x["delta"]) == float(d))
                    p = e["cohorts"]["dysarthric"]
                    vals["patient_wer"].append(e["patient_macro_wer"])
                    vals["patient_cer"].append(e["patient_macro_cer"])
                    vals["control_wer"].append(e["control_macro_wer"])
                    vals["control_cer"].append(e["control_macro_cer"])
                    vals["S_pp"].append(p["S_pp"]); vals["D_pp"].append(p["D_pp"]); vals["I_pp"].append(p["I_pp"])
                    vals["exact_acc"].append(p["exact_acc"]); vals["empty_rate"].append(p["empty_rate"])
                    vals["multi_ins_rate"].append(p["multi_ins_rate"])
                row = {k: round(statistics.mean(v), 6) for k, v in vals.items()}
            ref = t3["variants"][vn]["delta"][d]
            for a, b, lab in (("patient_wer", "patient_macro_wer", "wer"),
                              ("patient_cer", "patient_macro_cer", "cer"),
                              ("control_wer", "control_macro_wer", "control_wer"),
                              ("control_cer", "control_macro_cer", "control_cer")):
                if row[a] is None or ref.get(b) is None:
                    continue
                try:
                    assert_close(row[a], ref[b], f"T3 {vn}/{d}/{lab}")
                except ValueError as exc:
                    raise ValueError(str(exc))
                max_err = max(max_err, abs(row[a] - ref[b]))
            block["delta"][d] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
        out["variants"][vn] = block
    out["validation"] = {"status": "PASS", "max_abs_error": max_err, "tolerance": ATOL}
    return out


def md_report(report):
    L = ["# Table 1 mechanistic statistics (de-identified)", "",
         f"- core validation: **{report['validation']['status']}**; rows **{report['validation']['total_rows']}**; "
         f"max absolute metric error **{report['validation']['max_abs_error']:.3e}** (tolerance {ATOL:.0e}).", "",
         "- no raw text, audio path or speaker id is present; fold_xx labels are anonymous.", ""]
    L.append("## 1) V1 vs W2 paired correction matrix")
    L.append("| group | n_utt | both_exact | W2_only_exact | V1_only_exact | both_wrong |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for g in report["matrix"]["groups"]:
        c = g["counts"]; p = g["percent"]
        L.append(f"| {g['group']} | {g['n_utt']} | {c['both_exact']} ({p['both_exact']:.1f}%) | "
                 f"{c['W2_only_exact']} ({p['W2_only_exact']:.1f}%) | "
                 f"{c['V1_only_exact']} ({p['V1_only_exact']:.1f}%) | {c['both_wrong']} ({p['both_wrong']:.1f}%) |")
    L.append("")
    L.append("| group | subset | n | V1 mean char_edits | W2 mean char_edits | V1 mean hyp_words | W2 mean hyp_words | V1 mean hyp_chars | W2 mean hyp_chars |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in report["matrix"]["groups"]:
        for sub in ("both_wrong", "V1_only_exact"):
            x = g["focus"][sub]
            if x["n"]:
                L.append(f"| {g['group']} | {sub} | {x['n']} | {fmt(x['V1']['char_edits'])} | {fmt(x['W2']['char_edits'])} | "
                         f"{fmt(x['V1']['hyp_words'])} | {fmt(x['W2']['hyp_words'])} | {fmt(x['V1']['hyp_chars'])} | {fmt(x['W2']['hyp_chars'])} |")
    L.append("\n## 2) Duration confounding controls")
    L.append("### 2a) Cross severity × duration (all three buckets in JSON; >=3.5s shown)")
    L.append("| severity | duration | n_utt | low | arm | raw n/ref/S/D/I/char_edits/multi_ins | WER | I_pp |")
    L.append("|---|---|---:|---|---|---|---:|---:|")
    for cell in report["cross_severity_duration"]:
        if cell["duration"] != LONG:
            continue
        for s in DETAIL:
            r = cell["systems"][s]
            L.append(f"| {cell['outer']} | {cell['duration']} | {cell['n_utt']} | {cell['low_sample']} | {s} | "
                     f"{r['n_utt']}/{r['ref_words']}/{r['S']}/{r['D']}/{r['I']}/{r['char_edits']}/{r['multi_ins']} | {fmt(r['WER'])} | {fmt(r['I_pp'],2)} |")
    L.append("### 2b) Cross prompt_kind × duration (>=3.5s shown)")
    L.append("| prompt_kind | duration | n_utt | low | arm | raw n/ref/S/D/I/char_edits/multi_ins | WER | I_pp |")
    L.append("|---|---|---:|---|---|---|---:|---:|")
    for cell in report["cross_prompt_duration"]:
        if cell["duration"] != LONG:
            continue
        for s in DETAIL:
            r = cell["systems"][s]
            L.append(f"| {cell['outer']} | {cell['duration']} | {cell['n_utt']} | {cell['low_sample']} | {s} | "
                     f"{r['n_utt']}/{r['ref_words']}/{r['S']}/{r['D']}/{r['I']}/{r['char_edits']}/{r['multi_ins']} | {fmt(r['WER'])} | {fmt(r['I_pp'],2)} |")
    ws = report["within_speaker"]
    L.append("### 2c) Within-speaker short (<3.5s) vs long (>=3.5s)")
    L.append("| arm | short raw n/ref/S/D/I/char_edits/multi_ins | short WER | short I_pp | long raw n/ref/S/D/I/char_edits/multi_ins | long WER | long I_pp |")
    L.append("|---|---|---:|---:|---|---:|---:|")
    for s in DETAIL:
        a, b = ws["short"][s], ws["long"][s]
        L.append(f"| {s} | {a['n_utt']}/{a['ref_words']}/{a['S']}/{a['D']}/{a['I']}/{a['char_edits']}/{a['multi_ins']} | {fmt(a['WER'])} | {fmt(a['I_pp'],2)} | "
                 f"{b['n_utt']}/{b['ref_words']}/{b['S']}/{b['D']}/{b['I']}/{b['char_edits']}/{b['multi_ins']} | {fmt(b['WER'])} | {fmt(b['I_pp'],2)} |")
    L.append("| long W2 minus baseline | mean I_pp diff | long W2 lower count | long W2 higher count |")
    L.append("|---|---:|---:|---:|")
    for c in ("B2", "B3", "V1"):
        x = ws["long_w2_minus_baseline"][c]
        L.append(f"| W2−{c} | {fmt(x['mean_I_pp_diff'],2)} | {x['minus_counts']} | {x['plus_counts']} |")
    L.append("\n## 3) 11-speaker dev sensitivity and unified Table 3 fields")
    for key in ("sensitivity_full15", "sensitivity_11speaker"):
        b = report[key]
        L.append(f"### {b['label']} (n={b['n_speakers']}; excluded={','.join(b['excluded_folds']) or 'none'})")
        L.append("| metric | comparator | mean diff | wins/ties/losses | p two-sided | p_Holm | bootstrap 95% CI |")
        L.append("|---|---|---:|---|---:|---:|---|")
        for metric in ("wer", "cer"):
            for r in b["comparisons"][metric]:
                L.append(f"| {metric} | {r['comparator']} | {fmt(r['mean_diff'],6)} | "
                         f"{r['wins']}/{r['ties']}/{r['losses']} | {fmt_p(r['p_two_sided'])} | {fmt_p(r['p_holm'])} | "
                         f"[{fmt(r['bootstrap_ci95'][0],6)}, {fmt(r['bootstrap_ci95'][1],6)}] |")
    t3 = report["table3_full_fields"]
    L.append("### Table 3 unified fields (delta 0/3/4/5; all 8 variants)")
    L.append("| variant | delta | trainable | S_pp | D_pp | I_pp | exact% | empty% | multi_ins% |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for vn in t3["variant_order"]:
        for d in t3["delta_order"]:
            r = t3["variants"][vn]["delta"][d]
            L.append(f"| {vn} | {d} | {r['trainable'] if 'trainable' in r else t3['variants'][vn]['trainable']} | "
                     f"{fmt(r['S_pp'],2)} | {fmt(r['D_pp'],2)} | {fmt(r['I_pp'],2)} | "
                     f"{fmt(100*r['exact_acc'],2)} | {fmt(100*r['empty_rate'],2)} | {fmt(100*r['multi_ins_rate'],2)} |")
    return "\n".join(L) + "\n"


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def fmt_p(x):
    return "—" if x is None else f"{x:.3e}"


def build_report(rows_by_sys, recompute, reports_dir, diag_root, units_root, n_raw):
    val = validate_core(rows_by_sys, recompute, n_raw)
    groups = []
    groups.append({"group": "all", **matrix_group(rows_by_sys, lambda r: True)})
    for sev in SEVERITIES:
        groups.append({"group": f"severity:{sev}", **matrix_group(rows_by_sys, lambda r, s=sev: r["severity"] == s)})
    for kind, label in PROMPT_CLASSES:
        groups.append({"group": f"prompt:{kind}", "label": label,
                       **matrix_group(rows_by_sys, lambda r, k=kind: r["prompt_kind"] == k)})
    loops = {
        "cross_severity_duration": cross_cells(rows_by_sys, "severity", SEVERITIES),
        "cross_prompt_duration": cross_cells(rows_by_sys, "prompt_kind", [k for k, _ in PROMPT_CLASSES]),
    }
    for cells in loops.values():
        for cell in cells:
            for s in DETAIL:
                cell["systems"][s]["low_sample"] = cell["low_sample"]
    report = {
        "schema_version": "1.0",
        "report": "Table 1 mechanistic statistics (de-identified)",
        "validation": val,
        "definitions": {
            "systems": list(SYSTEMS),
            "exact": "zero word edits", "hyp_chars": "non-space characters in normalized hypothesis",
            "matrix_percent": "percent of utterances in the group",
            "duration_buckets": list(DURATIONS),
            "short_long": "<3.5s vs >=3.5s within each anonymous speaker",
            "low_sample": "cell has n_utt < 20; descriptive only",
            "sensitivity": "excluded folds 04/05/12/14 for the 11-speaker check; paired two-sided Wilcoxon + Holm across 5 comparators; 50,000 paired bootstrap (seed 2000)",
            "table3_full_fields": "read-only merge of frozen source reports and diag JSONs; original Table 3 report untouched",
        },
        "matrix": {"groups": groups},
        **loops,
        "within_speaker": within_speaker(rows_by_sys),
        "sensitivity_full15": sensitivity(rows_by_sys, (), "full 15-fold"),
        "sensitivity_11speaker": sensitivity(rows_by_sys, EXCLUDED_11, "11-speaker dev sensitivity (exclude fold_04/05/12/14)"),
        "table3_full_fields": table3_full(reports_dir, diag_root, units_root),
    }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-preds", type=Path, required=True)
    ap.add_argument("--extra-preds", type=Path, required=True)
    ap.add_argument("--recompute", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--reports-dir", type=Path, required=True)
    ap.add_argument("--table3-diag-root", type=Path, required=True)
    ap.add_argument("--table3-units-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    rows, n_raw = load_archive([a.old_preds, a.extra_preds], load_manifest(a.manifest))
    rc = json.loads(a.recompute.read_text(encoding="utf-8"))
    report = build_report(rows, rc, a.reports_dir, a.table3_diag_root, a.table3_units_root, n_raw)
    js = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    md = md_report(report)
    assert_clean(js, "json"); assert_clean(md, "md")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "table1_mechanistic_stats.json").write_text(js, encoding="utf-8")
    (a.out_dir / "table1_mechanistic_stats.md").write_text(md, encoding="utf-8")
    print(f"PASS rows={n_raw} max_abs_error={report['validation']['max_abs_error']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
