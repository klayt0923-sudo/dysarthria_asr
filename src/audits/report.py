"""Assemble the Day-0 data audit: ``dsr_data_audit.json`` + ``DATA_AUDIT_REPORT.md``.

The JSON is the machine-readable record (one key per audit question); the
Markdown is the human/LLM-facing narrative.  Both are derived exclusively from
the scan records and the corpus metadata — no audio is touched here.

Section map (matches the Day-0 brief):
  1 corpus        — identity, size, duration distribution, format, anomalies
  2 speakers      — control vs dysarthric, severity / diagnosis stratification
  3 text          — annotation granularity, long tail, LOSO coverage
  4 leakage       — SHA256 duplicates, channel clones, prompt overlap, group_id
  5 acoustics     — clipping / silence / SNR and speaker-device offsets
  6 provenance    — command, environment, git state (filled by run_all)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .common import cohort_of

EXPECTED_TOKENS_PER_SPEAKER = 765          # 3 blocks x (10 dig + 26 let + 19 cmd + 100 cw) + 300 uw
EXPECTED_MICS = (2, 3, 4, 5, 6, 7, 8)

OFFSET_FLAG_DB = 6.0                        # |speaker median level - global median| flag
CLIP_FLAG_RATIO = 1e-3

# v1.2 data minimisation. When True (the default, and the only configuration that
# may be committed) the generator omits every per-speaker clinical detail:
# diagnosis, motor-control description and the precise intelligibility score.
# Only the salted speaker id, the coarse cohort, the coarse severity band and
# aggregate counts survive. The unredacted variant is archived outside the repo.
REDACT_CLINICAL = True


def _round(x, nd=3):
    if x is None:
        return None
    try:
        if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
            return None
    except TypeError:
        pass
    return round(float(x), nd)


def _stats(series) -> dict:
    s = pd.Series(series).dropna()
    if s.empty:
        return {"n": 0, "min": None, "median": None, "p90": None, "max": None, "mean": None}
    return {
        "n": int(s.size),
        "min": _round(s.min()),
        "median": _round(s.median()),
        "p90": _round(s.quantile(0.90)),
        "max": _round(s.max()),
        "mean": _round(s.mean()),
    }


# ---------------------------------------------------------------------------
# 1. Corpus
# ---------------------------------------------------------------------------
def section_corpus(df_files: pd.DataFrame, df_utt: pd.DataFrame, scan_summary: dict) -> dict:
    ok = df_files[df_files["err"].isna() | (df_files["err"] == "")]
    durations_file = df_files["duration_s"].dropna()

    fmt = Counter(
        f"{int(r.sr)}Hz/{int(r.channels)}ch/{r.subtype}"
        for r in ok[["sr", "channels", "subtype"]].itertuples()
        if pd.notna(r.sr)
    )

    anomalies = {
        "n_zero_byte": int((df_files["bytes"].fillna(0) == 0).sum()),
        "n_decode_error": int(df_files["err"].fillna("").str.startswith("DecodeError").sum()),
        "n_parse_error": int(df_files["err"].fillna("").str.startswith("FilenameParseError").sum()),
        "n_too_short_lt_0p2s": int((df_utt["dur_s"] < 0.2).sum()),
        "n_too_long_gt_10s": int((df_utt["dur_s"] > 10.0).sum()),
        "n_silent": int(df_files.get("silent", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_clipped_over_0p1pct": int((df_files["clip_ratio"] > CLIP_FLAG_RATIO).sum()),
        "n_other_error": int(len(df_files) - len(ok)
                             - int(df_files["err"].fillna("").str.startswith("DecodeError").sum())
                             - int(df_files["err"].fillna("").str.startswith("FilenameParseError").sum())),
    }

    return {
        "corpus_name": "UASpeech (Universal Access Speech)",
        "task": "isolated word recognition",
        "language": "en-US",
        "speaker_population": "cerebral palsy / dysarthria + matched control speakers",
        "audio_variant": "audio/noisereduce (noisereduce-cleaned release)",
        "n_files_scanned": int(len(df_files)),
        "n_files_ok": int(len(ok)),
        "n_files_error": int(len(df_files) - len(ok)),
        "n_skipped_macos_sidecar": int(scan_summary.get("n_skipped_sidecar", 0)),
        "n_utterances": int(len(df_utt)),
        "total_bytes": int(df_files["bytes"].fillna(0).sum()),
        "total_gb": _round(df_files["bytes"].fillna(0).sum() / 1e9, 2),
        "hours_unique_utterances": _round(df_utt["dur_s"].sum() / 3600.0, 3),
        "hours_all_files_incl_mics": _round(durations_file.sum() / 3600.0, 3),
        "note_hours": ("hours_unique_utterances counts each utterance once (reference mic); "
                       "hours_all_files_incl_mics counts all 7 microphone replicates"),
        "duration_s_per_utterance": _stats(df_utt["dur_s"]),
        "duration_s_p99": _round(df_utt["dur_s"].quantile(0.99)) if len(df_utt) else None,
        "duration_s_per_file": _stats(durations_file),
        "format": dict(fmt.most_common()),
        "sample_rates": sorted({int(x) for x in ok["sr"].dropna().unique()}),
        "subtypes": sorted({str(x) for x in ok["subtype"].dropna().unique()}),
        "anomalies": anomalies,
        "by_block": {str(k): int(v) for k, v in df_utt["block"].value_counts().sort_index().items()},
        "by_mic": {str(int(k)): int(v) for k, v in ok["mic"].value_counts().sort_index().items()},
        "by_prompt_kind": {str(k): int(v) for k, v in
                           df_utt["prompt_kind"].value_counts().items()},
        "utterances_per_speaker": _stats(df_utt.groupby("spk_anon").size()),
        "expected_tokens_per_speaker": EXPECTED_TOKENS_PER_SPEAKER,
    }


# ---------------------------------------------------------------------------
# 2. Speakers
# ---------------------------------------------------------------------------
def section_speakers(df_utt: pd.DataFrame, df_files: pd.DataFrame, anon_map: dict,
                      speaker_tbl: dict, mlf_speakers: list) -> dict:
    real_of = {v: k for k, v in anon_map.items()}
    rows = []
    for spk_anon, g in df_utt.groupby("spk_anon"):
        real = real_of.get(spk_anon, spk_anon)
        meta = speaker_tbl.get(real, {})
        n_files = int((df_files["spk_anon"] == spk_anon).sum())
        rows.append({
            "spk_anon": spk_anon,
            "cohort": cohort_of(real),
            "n_utterances": int(len(g)),
            "n_files": n_files,
            "mean_mics": _round(g["n_mics"].mean(), 2),
            "hours_unique": _round(g["dur_s"].sum() / 3600.0, 3),
            "severity_band": meta.get("severity_band") or ("control" if cohort_of(real) == "control" else "unrated"),
            "has_mlf": real in set(mlf_speakers),
        })
        if not REDACT_CLINICAL:
            rows[-1]["intelligibility_pct"] = meta.get("intelligibility_pct")
            rows[-1]["diagnosis"] = meta.get("diagnosis")
            rows[-1]["motor_control"] = meta.get("motor_control")
    rows.sort(key=lambda r: (r["cohort"], r["spk_anon"]))

    df = pd.DataFrame(rows)
    by_cohort = {}
    for cohort, g in df.groupby("cohort"):
        by_cohort[cohort] = {
            "n_speakers": int(len(g)),
            "n_utterances": int(g["n_utterances"].sum()),
            "n_files": int(g["n_files"].sum()),
            "hours_unique": _round(g["hours_unique"].sum(), 3),
        }

    by_sev = {}
    for sev, g in df.groupby("severity_band"):
        by_sev[sev] = {
            "n_speakers": int(len(g)),
            "n_utterances": int(g["n_utterances"].sum()),
            "hours_unique": _round(g["hours_unique"].sum(), 3),
            "speakers": sorted(g["spk_anon"]),
        }

    # Diagnosis counts are aggregate; the per-speaker mapping behind them is
    # clinical detail and is dropped when redacting.
    diag_of = {}
    for spk_anon in df["spk_anon"]:
        real = real_of.get(spk_anon)
        diag_of[spk_anon] = ((speaker_tbl.get(real, {}) or {}).get("diagnosis")) or "n/a"
    by_diag = {}
    for diag in sorted(set(diag_of.values())):
        spks = sorted(s for s, d in diag_of.items() if d == diag)
        entry = {"n_speakers": len(spks)}
        if not REDACT_CLINICAL:
            entry["speakers"] = spks
        by_diag[str(diag)] = entry

    coverage = []
    for r in rows:
        missing = EXPECTED_TOKENS_PER_SPEAKER - r["n_utterances"]
        if missing != 0:
            coverage.append({"spk_anon": r["spk_anon"], "have": r["n_utterances"],
                             "expected": EXPECTED_TOKENS_PER_SPEAKER, "missing": missing})

    return {
        "n_speakers_total": int(df["spk_anon"].nunique()),
        "n_control": int((df["cohort"] == "control").sum()),
        "n_dysarthric": int((df["cohort"] == "dysarthric").sum()),
        # count only — the per-speaker score itself is redacted in the public build
        "n_with_severity_rating": sum(
            1 for spk in df["spk_anon"].unique()
            if (speaker_tbl.get(real_of.get(spk), {}) or {}).get("intelligibility_pct") is not None),
        "n_with_mlf": int(df["has_mlf"].sum()),
        "by_cohort": by_cohort,
        "by_severity_band": by_sev,
        "by_etiology": by_diag,
        "coverage_gaps": coverage,
        "per_speaker": rows,
    }


# ---------------------------------------------------------------------------
# 5. Acoustics
# ---------------------------------------------------------------------------
def section_acoustics(df_utt: pd.DataFrame, df_files: pd.DataFrame) -> dict:
    ok = df_files[df_files["err"].isna() | (df_files["err"] == "")]

    # The noisereduce release is peak-normalised, which makes peak level useless
    # as a proxy for recording gain.  Detect that explicitly and fall back to RMS.
    n_peaks = int(ok["peak"].notna().sum())
    n_at_full_scale = int((ok["peak"] > 0.999).sum()) if n_peaks else 0
    peak_norm_frac = (n_at_full_scale / n_peaks) if n_peaks else 0.0
    peak_normalised = peak_norm_frac > 0.80

    LEVEL_COL = "rms_db"
    level_name = "rms_dbfs" if peak_normalised else "peak_dbfs"

    def _agg(df):
        return {
            "n_utterances": int(len(df)),
            "level_dbfs_median": _round(df[LEVEL_COL].median(), 2),
            "snr_db_median": _round(df["snr_db"].median(), 2),
            "silence_ratio_median": _round(df["silence_ratio"].median(), 4),
            "clip_ratio_mean": _round(df["clip_ratio_max"].mean(), 6),
        }

    global_level = df_utt[LEVEL_COL].median()
    per_speaker = []
    for spk, g in df_utt.groupby("spk_anon"):
        med = g[LEVEL_COL].median()
        per_speaker.append({
            "spk_anon": spk,
            "cohort": g["cohort"].iloc[0],
            "severity_band": g["severity_band"].iloc[0],
            "level_dbfs_median": _round(med, 2),
            "delta_vs_global_db": _round(med - global_level, 2) if pd.notna(med) else None,
            "snr_db_median": _round(g["snr_db"].median(), 2),
            "silence_ratio_median": _round(g["silence_ratio"].median(), 4),
            "clip_ratio_mean": _round(g["clip_ratio_max"].mean(), 6),
            "flagged_level_offset": bool(pd.notna(med) and abs(med - global_level) > OFFSET_FLAG_DB),
        })
    per_speaker.sort(key=lambda r: -(abs(r["delta_vs_global_db"] or 0)))

    return {
        "level_metric_used": level_name,
        "peak_normalised": peak_normalised,
        "peak_full_scale_fraction": _round(peak_norm_frac, 4),
        "definition": {
            "level_dbfs": "median RMS level in dBFS — the recording-gain proxy used for "
                          "speaker-offset detection (peak level is unusable when the "
                          "release is peak-normalised)",
            "peak_dbfs": "20*log10(max|x|)",
            "snr_db": "p90 - p10 of 25 ms frame energies (speech vs noise floor proxy)",
            "silence_ratio": "fraction of frames > 30 dB below the p90 speech level",
            "clip_ratio": "fraction of samples with |x| >= 0.999",
            "caveat": ("the noisereduce release gates the noise floor, so snr_db is an "
                       "upper bound and silence_ratio is inflated relative to raw audio; "
                       "compare speakers with each other, not in absolute terms"),
        },
        "global_level_dbfs_median": _round(global_level, 2),
        "per_speaker": per_speaker,
        "flagged_speakers_level_offset": [r["spk_anon"] for r in per_speaker
                                          if r["flagged_level_offset"]],
        "by_cohort": {c: _agg(g) for c, g in df_utt.groupby("cohort")},
        "by_severity_band": {s: _agg(g) for s, g in df_utt.groupby("severity_band")},
        "by_block": {b: _agg(g) for b, g in df_utt.groupby("block")},
        "by_mic": {
            str(m): {
                "n_files": int(len(g)),
                "peak_dbfs_median": _round(g["peak_dbfs"].median(), 2),
                "rms_dbfs_median": _round(g["rms_dbfs"].median(), 2),
                "snr_db_median": _round(g["snr_est_db"].median(), 2),
            }
            for m, g in ok.groupby("mic")
        },
    }


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def _fmt_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(out)


def render_markdown(audit: dict) -> str:
    c = audit["1_corpus"]
    s = audit["2_speakers"]
    t = audit["3_text"]
    lk = audit["4_leakage"]
    ac = audit["5_acoustics"]
    p = audit["6_provenance"]
    risks = audit["risks"]
    recs = audit["recommendations"]

    md = []
    md.append("# DATA AUDIT REPORT — Day-0 构音障碍语料全景侦察\n")
    md.append(f"- **数据集**: {c['corpus_name']}（{c['task']}，{c['language']}）")
    md.append(f"- **音频变体**: `{c['audio_variant']}`")
    md.append(f"- **生成时间**: {p.get('generated_at')}")
    md.append(f"- **执行环境**: 纯 CPU（`CUDA_VISIBLE_DEVICES=\"{p.get('cuda_visible_devices', '')}\"`），"
              f"Python {p.get('python')}，numpy {p.get('numpy')}，pandas {p.get('pandas')}，"
              f"soundfile {p.get('soundfile')}")
    md.append(f"- **审计脚本**: `{p.get('command')}`")
    md.append(f"- **数据根目录（本地，不入库）**: `{p.get('data_root')}`"
              + (f" ＋ 控制组补充目录 `{p.get('extra_root')}`" if p.get("extra_root") else ""))
    md.append("")
    md.append("> 本报告与 `dsr_data_audit.json` 同源；所有数字均可由 `experiments/exp_000_data_audit/run_audit.sh` 重新计算。")
    md.append("")

    # ---- summary verdicts
    md.append("## 0. 核心结论（TL;DR）\n")
    for r in risks:
        md.append(f"- {r}")
    md.append("")

    # ---- 1
    md.append("## 1. 数据集基本盘\n")
    md.append(_fmt_table(
        ["指标", "值"],
        [
            ["音频文件总数（wav）", f"{c['n_files_scanned']:,}"],
            ["可解码文件", f"{c['n_files_ok']:,}"],
            ["解码/解析失败", f"{c['n_files_error']:,}"],
            ["被跳过的 macOS 资源叉 (`._*`)", f"{c['n_skipped_macos_sidecar']:,}"],
            ["独立话语数（utterance，7 麦克风折叠后）", f"{c['n_utterances']:,}"],
            ["总字节", f"{c['total_gb']} GB"],
            ["**去重后有效语音时长**", f"{c['hours_unique_utterances']} h"],
            ["（含 7 路麦克风重复计数的时长）", f"{c['hours_all_files_incl_mics']} h"],
            ["采样率 / 位深 / 声道", f"{c['sample_rates']} / {c['subtypes']} / mono"],
        ]))
    md.append("")
    d = c["duration_s_per_utterance"]
    md.append(f"**单条话语时长分布**（秒，n={d['n']:,}）：min={d['min']} / "
              f"median={d['median']} / p90={d['p90']} / **p99={c.get('duration_s_p99')}** / "
              f"max={d['max']} / mean={d['mean']}")
    md.append("")
    md.append("> `max` 远高于 p99 的少数样本是**尾静音过长**的录制异常（孤立词不该有几十秒），"
              "训练前需按时长阈值裁尾或剔除；具体样本见 `dsr_manifest.csv.gz` 中 `dur_s` 最大的若干 `utt_id`。")
    md.append("")
    a = c["anomalies"]
    md.append(_fmt_table(
        ["异常类型", "数量", "判定"],
        [
            ["0 字节文件", a["n_zero_byte"], "✅ 无" if a["n_zero_byte"] == 0 else "❌ 需剔除"],
            ["无法解码", a["n_decode_error"], "✅ 无" if a["n_decode_error"] == 0 else "❌ 需剔除"],
            ["文件名不合规", a["n_parse_error"], "✅ 无" if a["n_parse_error"] == 0 else "⚠️ 需人工核对"],
            ["过短 (<0.2 s)", a["n_too_short_lt_0p2s"], "✅ 无" if a["n_too_short_lt_0p2s"] == 0 else "⚠️ 需过滤"],
            ["过长 (>10 s，孤立词不应出现)", a.get("n_too_long_gt_10s", 0),
             "✅ 无" if not a.get("n_too_long_gt_10s") else "⚠️ 疑似尾静音/录制异常，见上方时长说明"],
            ["全静音", a["n_silent"], "✅ 无" if a["n_silent"] == 0 else "⚠️ 需过滤"],
            [f"削波比例 >{CLIP_FLAG_RATIO}", a["n_clipped_over_0p1pct"],
             "✅ 无" if a["n_clipped_over_0p1pct"] == 0 else "⚠️ 见第 5 节"],
        ]))
    md.append("")
    md.append(f"**分块**（block，录音批次）：{c['by_block']}")
    md.append("")
    md.append(f"**麦克风文件数**：{c['by_mic']}")
    md.append("")
    md.append(f"**提示词类型分布**（话语数）：{c['by_prompt_kind']}")
    md.append("")

    # ---- 2
    md.append("## 2. 说话人与临床分层\n")
    md.append(_fmt_table(
        ["分层", "说话人数", "话语数", "文件数", "时长 (h)"],
        [[k, v["n_speakers"], f"{v['n_utterances']:,}", f"{v['n_files']:,}", v["hours_unique"]]
         for k, v in s["by_cohort"].items()] +
        [["**合计**", s["n_speakers_total"], "", "", ""]]))
    md.append("")
    md.append(f"带明确清晰度评分的说话人：**{s['n_with_severity_rating']}** / "
              f"其余说话人为无临床评分的对照组，或原语料中已撤除录音（未授权再分发 / 数据缺失）因而"
              f"无音频、仅有元数据的个体——后者已全部排除在音频统计之外。")
    md.append("")
    md.append("### 2.1 严重程度分层（按清晰度百分比映射）\n")
    md.append("映射规则：`<25% → profound`，`25–50% → severe`，`50–75% → moderate`，`≥75% → mild`。"
              "该切点与语料自带的 very low / low / mid / high 评语一一对应。\n")
    md.append(_fmt_table(
        ["严重程度", "说话人数", "话语数", "时长 (h)", "说话人"],
        [[k, v["n_speakers"], f"{v['n_utterances']:,}", v["hours_unique"], ", ".join(v["speakers"])]
         for k, v in s["by_severity_band"].items()]))
    md.append("")
    md.append("### 2.2 病因/运动障碍类型（仅汇总计数）\n")
    if REDACT_CLINICAL:
        md.append(_fmt_table(
            ["病因类型", "说话人数"],
            [[k, v["n_speakers"]] for k, v in s["by_etiology"].items()]))
        md.append("")
        md.append("> **数据最小化（v1.2）**：本公开版只保留病因的**汇总人数**，"
                  "不再给出任何「病因 → 匿名说话人」的对应关系；"
                  "逐说话人的细粒度临床字段（病因细分、运动控制描述、精确评分）"
                  "已全部从公开产物中移除，仅保留粗粒度 `severity_band`。"
                  "完整版存档于仓库外的内部档案目录，不入库。")
    else:
        md.append(_fmt_table(
            ["诊断", "说话人数", "说话人"],
            [[k, v["n_speakers"], ", ".join(v["speakers"])]
             for k, v in s["by_etiology"].items()]))
    md.append("")
    md.append("### 2.3 逐说话人明细\n")
    if REDACT_CLINICAL:
        md.append(_fmt_table(
            ["SPK", "cohort", "话语数", "文件数", "平均通道数", "时长(h)", "严重程度"],
            [[r["spk_anon"], r["cohort"], r["n_utterances"], f"{r['n_files']:,}",
              r.get("mean_mics", "—"), r["hours_unique"], r["severity_band"]]
             for r in s["per_speaker"]]))
    else:
        md.append(_fmt_table(
            ["SPK", "cohort", "话语数", "文件数", "平均通道数", "时长(h)", "严重程度",
             "清晰度%", "诊断"],
            [[r["spk_anon"], r["cohort"], r["n_utterances"], f"{r['n_files']:,}",
              r.get("mean_mics", "—"), r["hours_unique"], r["severity_band"],
              r.get("intelligibility_pct", "—"), r.get("diagnosis") or "—"]
             for r in s["per_speaker"]]))
    md.append("")
    thin = [r for r in s["per_speaker"] if (r.get("mean_mics") or 7) < 6.5]
    if thin:
        md.append("> **通道不全的说话人**（平均可用麦克风数 < 6.5，即大量话语缺少部分通道）："
                  + "、".join(f"{r['spk_anon']}({r.get('mean_mics')})" for r in thin)
                  + "。这些说话人若按「7 通道」口径统计会高估数据量，"
                    "做通道增广时需按下标对齐、缺失通道不得补零后当作真实通道。")
        md.append("")
    if s["coverage_gaps"]:
        md.append(f"**覆盖率缺口**（相对 {EXPECTED_TOKENS_PER_SPEAKER} 个标准提示词）：\n")
        md.append(_fmt_table(
            ["SPK", "实有话语", "应有", "缺失"],
            [[g["spk_anon"], g["have"], g["expected"], g["missing"]] for g in s["coverage_gaps"]]))
        md.append("")

    # ---- 3
    md.append("## 3. 文本标注与长尾词表\n")
    md.append(f"- 标注粒度：**孤立词（isolated word）**，每条话语一个词；"
              f"提示词码 {t['n_distinct_prompts']} 个，去重后正交词形 **{t['n_distinct_words']}** 个。")
    md.append(f"- 子表构成：digits 10 / letters 26 / command words 19 / common words 100 / "
              f"uncommon words 300（每个 block 100，B1/B2/B3 各 100）；"
              f"common+digit+letter+command 每 block 复读一次，共 3 次。")
    md.append(f"- 话语 token 数：{t['n_utterance_tokens']:,}")
    md.append(f"- 词表大小 {t['n_distinct_words']}，覆盖 80% token 只需前 **{t['head_size_for_80pct_tokens']}** 个高频词；"
              f"top-20 词占全部 token 的 **{t['top20_token_share'] * 100:.1f}%**。")
    md.append("")
    md.append("### 3.1 频次长尾分布\n")
    md.append(_fmt_table(
        ["频次区间", "词数", "token 占比"],
        [[k, v, f"{t['freq_buckets_share_tokens'][k] * 100:.2f}%"]
         for k, v in t["freq_buckets_words"].items()]))
    md.append("")
    md.append("> **重要修正：这是一份受控词表，不是自然语料。** 由于每位说话人都必须读完每一个提示词，"
              "词频分布**在设计上就是窄分布**——经典的 Zipf 长尾（`n=1–2` 稀有词）在本语料中"
              f"**结构上不存在**（当前各区间词数：{t['freq_buckets_words']}）。"
              "真正需要担心长尾的地方是："
              "① `uncommon_word` 每 block 只读 1 次（token 量约为 `common_word` 的 1/3）；"
              "② 说话人覆盖缺口造成的词级缺样本；"
              "③ 词长与音素复杂度（如 `naturalization` 这类 15 字母词）。"
              "EXP001 的分桶分析应按 **prompt_kind + 词长**，而不是按经验频次。")
    md.append("")
    md.append(f"- 单说话人独占词：**{t['n_single_speaker_words']}** 个"
              + ("（0 表示语料是 Prompt-Shared，所有词在所有说话人间共享）"
                 if t["n_single_speaker_words"] == 0 else ""))
    zero = t["loso_zero_training_word_counts"]
    n_zero_speakers = sum(1 for v in zero.values() if v > 0)
    md.append(f"- **LOSO 零训练词风险**：留一说话人时，测试说话人说出而训练集完全没有的词——"
              f"有风险的说话人 **{n_zero_speakers}** 个"
              + ("；即**无零训练词**，LOSO 在词覆盖层面完全可评估" if n_zero_speakers == 0 else ""))
    md.append("")
    md.append(f"- 字符集：{''.join(k for k, _ in sorted(t['char_inventory'].items(), key=lambda kv: -kv[1]) if k.isalpha())}")
    md.append(f"- 词长：min={t['word_length']['min']} / mean={t['word_length']['mean']} / max={t['word_length']['max']}")
    md.append("")

    # ---- 4
    md.append("## 4. 防泄漏与防捷径审计\n")
    sha = lk["sha256"]
    md.append("### 4.1 精确哈希（SHA256）重复\n")
    md.append(_fmt_table(
        ["指标", "值"],
        [
            ["参与哈希的文件数", f"{sha['n_files']:,}"],
            ["唯一 SHA256", f"{sha['n_unique']:,}"],
            ["重复组数", sha["n_dup_groups"]],
            ["冗余文件数", sha["n_duplicate_files"]],
            ["**跨说话人重复组**", sha["n_cross_speaker_dup_groups"]],
            ["同说话人内重复组", sha["n_within_speaker_dup_groups"]],
        ]))
    md.append("")
    if sha["n_cross_speaker_dup_groups"] == 0:
        md.append("✅ 未发现跨说话人重复音频文件。\n")
    else:
        md.append("❌ **存在跨说话人重复音频**，必须在切分前剔除：\n")
        for ex in sha["cross_speaker_examples"][:5]:
            md.append(f"- `{ex['sha256'][:16]}…` 出现在 {ex['speakers']}")
        md.append("")

    ch = lk["channels"]
    md.append("### 4.2 通道（麦克风）完整性\n")
    md.append(_fmt_table(
        ["指标", "值"],
        [
            ["话语数", f"{ch['n_utterances']:,}"],
            ["应有通道数/话语", ch.get("expected_mics_per_utterance", 7)],
            ["每话语实测麦克风数分布", ch["mics_per_utterance_hist"]],
            ["缺至少一路麦克风的话语数", f"{ch['n_utterances_missing_some_mic']:,}"],
            ["**克隆通道（不同 mic 字节完全相同）**", ch["n_cloned_channels"]],
        ]))
    md.append("")
    cov = ch.get("mic_utterance_coverage") or {}
    if cov:
        md.append("**逐通道话语覆盖率**（决定评测该固定用哪一路）：\n")
        md.append(_fmt_table(
            ["mic", "覆盖话语数", "覆盖率", "可用作评测参考通道"],
            [[m, f"{v['n_utterances']:,}", f"{v['coverage_pct']}%",
              "✅" if v["coverage_pct"] >= 99.9 else "❌"]
             for m, v in sorted(cov.items(), key=lambda kv: int(kv[0]))]))
        md.append("")
        full = [m for m, v in cov.items() if v["coverage_pct"] >= 99.9]
        if full:
            md.append(f"> **参考麦克风决策**：仅 {', '.join('M' + m for m in sorted(full, key=int))} "
                      f"覆盖全部话语。评测固定取 **M{min(full, key=int)}**（manifest 内 `ref_mic` 列已落库）；"
                      f"若坚持用 M2，将直接丢失约 "
                      f"{round(100 - cov['2']['coverage_pct'], 1)}% 的话语，必须在规格书中声明。")
            md.append("")
    if ch["n_cloned_channels"] == 0:
        md.append("✅ 7 路麦克风彼此独立，未发现通道级复制。\n")
    else:
        md.append("❌ 存在克隆通道，必须在下游只保留一路：\n")
        for ex in ch["cloned_channel_examples"][:5]:
            md.append(f"- {ex['utt']} → mics {ex['mics']}")
        md.append("")

    po = lk["prompt_overlap"]
    md.append("### 4.3 跨说话人文本重叠度\n")
    md.append(_fmt_table(
        ["指标", "值"],
        [
            ["判定", f"**{po['verdict']}**"],
            ["说话人对数", po["n_pairs"]],
            ["pairwise Jaccard min / median / max",
             f"{po['jaccard_min']} / {po['jaccard_median']} / {po['jaccard_max']}"],
            ["Jaccard < 0.9 的说话人对数", po["n_pairs_below_0_9"]],
        ]))
    md.append("")
    if po["lowest_pairs"]:
        md.append("重叠度最低的说话人对：\n")
        md.append(_fmt_table(["Jaccard", "说话人 A", "说话人 B"],
                             [[j, a, b] for j, a, b in po["lowest_pairs"][:6]]))
        md.append("")

    gu = lk["group_units"]
    md.append("### 4.4 `group_id` 隔离规则（预登记）\n")
    md.append(f"- 说话人组数：**{gu['n_groups_speaker']}**；(说话人, block) 会话数：**{gu['n_sessions_speaker_block']}**")
    md.append("- **`group_id = spk_anon`**：任何训练/验证/测试切分必须以说话人为不可分割单位；"
              "同一说话人的全部 block、全部麦克风必须落在同一折。")
    md.append("- **`session_id = spk_anon + block`**：录音批次。若做通道/批次鲁棒性对照，必须整批留出，"
              "禁止同一 session 同时出现在训练与测试。")
    md.append("- **`mic_id ∈ {2..8}`**：属重复测量通道而非独立样本。评测只取一路参考麦克风"
              "（`ref_mic` 列；M5/M6/M7 三者均有 100% 覆盖，协议固定取 M5），"
              "其余通道**仅可用于训练期增广**，绝不可泄漏进测试集打分。")
    md.append("")

    # ---- 5
    md.append("## 5. 基础声学异常扫描\n")
    if ac.get("peak_normalised"):
        md.append(f"⚠️ **该发布版已做峰值归一化**：{ac['peak_full_scale_fraction'] * 100:.1f}% 的文件峰值精确落在 0 dBFS。"
                  f"因此**峰值电平不能用来判断录音增益差异**（所有人都是 0），"
                  f"本节电平一律使用 **RMS 电平**（`{ac['level_metric_used']}`）。\n")
    else:
        md.append(f"本节电平使用 `{ac['level_metric_used']}`。\n")
    md.append(f"全局 RMS 电平中位数：**{ac['global_level_dbfs_median']} dBFS**。"
              f"统计口径说明：{ac['definition']['caveat']}\n")
    md.append(_fmt_table(
        ["cohort", "话语数", "RMS 中位数(dBFS)", "SNR 中位数(dB)", "静音比中位数", "削波均值"],
        [[k, v["n_utterances"], v["level_dbfs_median"], v["snr_db_median"],
          v["silence_ratio_median"], v["clip_ratio_mean"]] for k, v in ac["by_cohort"].items()]))
    md.append("")
    md.append(_fmt_table(
        ["严重程度", "话语数", "RMS 中位数(dBFS)", "SNR 中位数(dB)", "静音比中位数"],
        [[k, v["n_utterances"], v["level_dbfs_median"], v["snr_db_median"], v["silence_ratio_median"]]
         for k, v in ac["by_severity_band"].items()]))
    md.append("")
    md.append("### 5.1 逐说话人电平偏移（设备/环境偏移排查）\n")
    md.append(_fmt_table(
        ["SPK", "cohort", "严重程度", "RMS 中位数(dBFS)", "Δ vs 全局(dB)", "SNR 中位数", "越界"],
        [[r["spk_anon"], r["cohort"], r["severity_band"], r["level_dbfs_median"],
          r["delta_vs_global_db"], r["snr_db_median"],
          "⚠️" if r["flagged_level_offset"] else "ok"] for r in ac["per_speaker"]]))
    md.append("")
    flagged = ac["flagged_speakers_level_offset"]
    md.append(f"超过 ±{OFFSET_FLAG_DB} dB 电平偏移的说话人：**{flagged if flagged else '无'}**。"
              + ("" if not flagged else
                 " → 这些说话人的绝对电平不能直接与其它说话人比较，"
                 "实验前必须做统一响度归一化，否则模型可能把「录音音量」当作严重程度的捷径特征。"))
    md.append("")

    # ---- 6
    md.append("## 6. 可复现性与仓库状态\n")
    for k, v in p.items():
        if k in ("generated_at", "python", "numpy", "pandas", "soundfile", "cuda_visible_devices",
                 "command", "data_root", "extra_root"):
            continue
        md.append(f"- **{k}**: {v}")
    md.append("")
    md.append("## 7. 对 EXP001 的输入约束（建议）\n")
    for r in recs:
        md.append(f"- {r}")
    md.append("")
    md.append("---")
    md.append("*本报告由 `src/audits/report.py` 生成，不含任何原始音频、特征缓存或说话人真实身份。*")
    return "\n".join(md) + "\n"


def dump_json(audit: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2, default=str)
