"""Day-0 audit orchestration.

    python -m src.audits.run_all --data-root /path/to/UASpeech --scan scan.jsonl --out-dir experiments/exp_000_data_audit

Produces, in ``--out-dir``:
    dsr_manifest.csv.gz        anonymised utterance-level manifest  (committed)
    dsr_speaker_summary.csv    anonymised per-speaker table        (committed)
    dsr_vocab_freq.csv.gz      word -> token count                 (committed)
    dsr_data_audit.json        machine-readable audit              (committed)
    DATA_AUDIT_REPORT.md       narrative report                    (committed)
and, only when ``--local-manifest`` is given,
    dsr_file_manifest.csv.gz   full file-level SHA256 manifest     (NEVER committed)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import build_manifest, leakage, report, text_stats, uaspeech_meta
from .common import AUDIO_SUBDIR, build_speaker_map, cohort_of, load_salt


# ---------------------------------------------------------------------------
def load_scan(path: str) -> list:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def _derive_risks(audit: dict) -> list:
    c, s, t = audit["1_corpus"], audit["2_speakers"], audit["3_text"]
    lk, ac = audit["4_leakage"], audit["5_acoustics"]
    risks = []

    risks.append(
        f"语料为 **{c['corpus_name']}**，任务是 **{c['task']}**，"
        f"有效语音 {c['hours_unique_utterances']} h / {c['n_utterances']:,} 条话语 / "
        f"{s['n_speakers_total']} 位说话人（control {s['n_control']} + dysarthric {s['n_dysarthric']}）。")

    if lk["sha256"]["n_cross_speaker_dup_groups"] == 0:
        risks.append("✅ **无跨说话人重复音频**，SHA256 层面干净，不存在「换个人就重复」的硬泄漏。")
    else:
        risks.append(f"❌ **发现 {lk['sha256']['n_cross_speaker_dup_groups']} 组跨说话人重复音频**，"
                     f"切分前必须按 SHA256 去重。")

    if lk["channels"]["n_cloned_channels"] == 0:
        risks.append("✅ **7 路麦克风互相独立**（无克隆通道）；但 mic 是重复测量通道，"
                     "评测只能取一路，否则同一条话语会被重复计分。")
    else:
        risks.append(f"❌ 发现 {lk['channels']['n_cloned_channels']} 条克隆通道，必须只保留一路。")

    po = lk["prompt_overlap"]
    if po["verdict"] == "prompt_shared":
        risks.append(f"✅ **Prompt-Shared**（pairwise Jaccard 中位数 {po['jaccard_median']}）："
                     f"所有说话人读同一套固定词表 → LOSO 评测中「测试词在训练集出现过」有保障，"
                     f"但这也意味着**零训练词风险为 0**，模型考核的是「新说话人 × 旧词表」的泛化。")
    else:
        risks.append(f"⚠️ **Prompt-Disjoint / 不齐整**（Jaccard min={po['jaccard_min']}）："
                     f"LOSO 会同时考「新说话人 + 新词」，需单列零训练词子集指标。")

    if t["n_single_speaker_words"] == 0:
        risks.append("✅ 无单说话人独占词，词表在说话人间完全共享。")

    flagged = ac["flagged_speakers_level_offset"]
    if flagged:
        risks.append(f"⚠️ **录音电平存在说话人级偏移**：{len(flagged)} 位说话人的 RMS 电平偏离全局中位数 "
                     f"超过 ±{report.OFFSET_FLAG_DB} dB（{', '.join(flagged[:6])}"
                     f"{'…' if len(flagged) > 6 else ''}）。"
                     f"若不做响度归一化，模型可能把「录音音量」当成严重程度的捷径特征。")
    else:
        risks.append(f"✅ 各说话人 RMS 电平一致（无 ±{report.OFFSET_FLAG_DB} dB 以上离群），设备偏移风险低。"
                     + ("注意：该发布版已做**峰值归一化**，因此该结论只能用 RMS 电平得出，"
                        "不能看峰值。" if ac.get("peak_normalised") else ""))

    ch = lk["channels"]
    cov = ch.get("mic_utterance_coverage") or {}
    thin = [m for m, v in cov.items() if v["coverage_pct"] < 99.9]
    if thin:
        risks.append(f"⚠️ **通道覆盖不全**：M{', M'.join(sorted(thin, key=int))} 无法覆盖全部话语"
                     f"（最差的 M2 仅覆盖 {cov['2']['coverage_pct'] if '2' in cov else '?'}%）。"
                     f"评测参考麦克风必须固定为 100% 覆盖的通道，否则评测集会因通道缺失而缩水。")

    sev = s["by_severity_band"]
    severe_small = [k for k, v in sev.items() if k in ("profound", "severe") and v["n_speakers"] <= 3]
    if severe_small:
        risks.append(f"⚠️ **重度层样本偏少**：{'/'.join(severe_small)} 各仅 "
                     f"{min(sev[k]['n_speakers'] for k in severe_small)} 位说话人，"
                     f"分层 CER 的置信区间会很宽，必须用配对 Bootstrap 而不是点估计下结论。")

    if s["coverage_gaps"]:
        gaps = ", ".join(f"{g['spk_anon']}(-{g['missing']})" for g in s["coverage_gaps"][:6])
        risks.append(f"⚠️ **提示词覆盖不全**：{len(s['coverage_gaps'])} 位说话人未录满 "
                     f"{c['expected_tokens_per_speaker']} 个提示词（{gaps}"
                     f"{'…' if len(s['coverage_gaps']) > 6 else ''}），评测需按词表交集对齐。")

    unrated = [r["spk_anon"] for r in s["per_speaker"] if r["severity_band"] == "unrated"]
    if unrated:
        risks.append(f"⚠️ 有 {len(unrated)} 位说话人无清晰度评分（{', '.join(unrated)}），"
                     f"分层分析时需单列为 `unrated`，不可静默归入某一层。")

    return risks


def _derive_recommendations(audit: dict) -> list:
    s, t = audit["2_speakers"], audit["3_text"]
    recs = []
    recs.append(f"**LOSO 协议**：以 {s['n_speakers_total']} 位说话人为折，`group_id=spk_anon`；"
                f"每折 1 位测试说话人，其余全部训练。报告宏平均 + 每位说话人单独 CER。")
    recs.append("**评测只用一路参考麦克风**（M5，唯一 100% 覆盖的通道；见 §4.2），"
                "M2–M4/M6–M8 仅用于训练期通道增广；若要做通道鲁棒性实验，整路留出（hold out 整个 mic 索引）。")
    recs.append("**统一响度归一化**（RMS 归一到固定 dBFS）后再比较说话人——该发布版已峰值归一化，"
                "峰值归一化是无效操作，必须用 RMS/LUFS，并在消融中验证归一化前后 CER 差异。")
    recs.append(f"**词表规模小**（{t['n_distinct_words']} 词 / {t['n_utterance_tokens']:,} token）："
                f"从头训练不可行，EXP001 必须以预训练语音主干（Whisper / wav2vec2 / HuBERT）为基线。")
    recs.append("**统计口径**：所有 CER/WER 配 **paired bootstrap 95% CI**（按 utterance 重采样，"
                "1000 次以上），并报告分严重程度层的 CER。")
    recs.append("**数据切分产物**：`configs/splits/` 下只存纯文本 fold 列表（spk_anon + utt_id），"
                "不入库任何音频/特征。")
    recs.append("**Bad Case 分析**：按 `prompt_kind`（uncommon > common > command/letter/digit）"
                "与词长分桶，定位长尾词退化。")
    return recs


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Day-0 UASpeech audit orchestration")
    ap.add_argument("--data-root", default=os.environ.get("DSR_DATA_ROOT", "datasets/UASpeech"))
    ap.add_argument("--extra-root", default=None,
                    help="additional audio root (e.g. extracted control-speaker audio)")
    ap.add_argument("--scan", required=True, help="scan_audio JSONL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local-manifest", default=None,
                    help="write the file-level manifest here (keep OUTSIDE git)")
    ap.add_argument("--salt-file", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[audit] loading scan {args.scan}", file=sys.stderr)
    records = load_scan(args.scan)
    print(f"[audit] {len(records):,} file records", file=sys.stderr)

    print("[audit] loading corpus metadata", file=sys.stderr)
    bundle = uaspeech_meta.load_all(args.data_root)
    speaker_tbl, word_tbl = bundle["speakers"], bundle["words"]

    speakers = sorted({r["spk"] for r in records if r.get("spk")})
    salt = load_salt(args.salt_file)
    anon_map = build_speaker_map(speakers, salt)
    print(f"[audit] {len(speakers)} speakers -> anonymised ids", file=sys.stderr)

    # utterance aggregation + manifests
    utt_rows = build_manifest.aggregate_utterances(records, word_tbl, speaker_tbl, anon_map)
    manifest_path = out_dir / "dsr_manifest.csv.gz"
    n_utt = build_manifest.write_csv_gz(utt_rows, manifest_path, build_manifest.MANIFEST_COLUMNS)
    print(f"[audit] utterance manifest: {n_utt:,} rows -> {manifest_path}", file=sys.stderr)

    if args.local_manifest:
        audio_root = str(Path(args.data_root) / AUDIO_SUBDIR)
        n_f = build_manifest.write_file_manifest(records, audio_root, anon_map, args.local_manifest)
        print(f"[audit] file manifest (LOCAL ONLY): {n_f:,} rows -> {args.local_manifest}",
              file=sys.stderr)

    # Per-speaker side table. Data-minimised (v1.1): no diagnosis, no motor
    # control, no precise intelligibility score — only the salted speaker id, the
    # coarse cohort, the coarse severity band and utterance counts.
    df_utt = pd.DataFrame(utt_rows)
    spk_summary = (df_utt.groupby(["spk_anon", "cohort", "severity_band"], dropna=False)
                   .agg(n_utterances=("utt_id", "size"),
                        dur_s_sum=("dur_s", "sum"),
                        dur_s_median=("dur_s", "median"),
                        snr_db_median=("snr_db", "median"),
                        peak_dbfs_median=("peak_dbfs", "median"))
                   .reset_index())
    spk_summary["hours_unique"] = (spk_summary["dur_s_sum"] / 3600.0).round(4)
    spk_summary.drop(columns=["dur_s_sum"], inplace=True)
    spk_summary.sort_values(["cohort", "spk_anon"]).to_csv(
        out_dir / "dsr_speaker_summary.csv", index=False, encoding="utf-8")

    vocab = (df_utt.assign(word=df_utt["word"].str.lower())
             .groupby("word").agg(token_count=("utt_id", "size"),
                                  n_speakers=("spk_anon", "nunique"),
                                  prompt_kinds=("prompt_kind", lambda x: "|".join(sorted(set(x)))))
             .reset_index().sort_values("token_count", ascending=False))
    build_manifest.write_csv_gz(vocab.to_dict("records"), out_dir / "dsr_vocab_freq.csv.gz",
                                ["word", "token_count", "n_speakers", "prompt_kinds"])

    # analyses
    print("[audit] leakage analysis", file=sys.stderr)
    lk = leakage.analyse_leakage(records, utt_rows, anon_map)
    print("[audit] text analysis", file=sys.stderr)
    tx = text_stats.analyse_text(utt_rows)

    df_files = pd.DataFrame(records)
    df_files["spk_anon"] = df_files["spk"].map(anon_map)
    for col in ("err",):
        df_files[col] = df_files.get(col, "").fillna("")
    if "silent" not in df_files:
        df_files["silent"] = False
    df_files["silent"] = df_files["silent"].fillna(False)

    scan_summary = {"n_skipped_sidecar": 0}
    sidecar_file = Path(str(args.scan) + ".summary.json")
    if sidecar_file.exists():
        try:
            scan_summary = json.loads(sidecar_file.read_text())
        except Exception:  # noqa: BLE001
            pass

    import soundfile

    audit = {
        "schema_version": "1.0",
        "1_corpus": report.section_corpus(df_files, df_utt, scan_summary),
        "2_speakers": report.section_speakers(df_utt, df_files, anon_map, speaker_tbl,
                                              bundle["mlf_speakers"]),
        "3_text": tx,
        "4_leakage": lk,
        "5_acoustics": report.section_acoustics(df_utt, df_files),
        "6_provenance": {
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "soundfile": soundfile.__version__,
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
            "gpu_used": False,
            "command": "python -m src.audits.run_all --data-root <root> --scan <scan.jsonl> "
                       "--out-dir experiments/exp_000_data_audit",
            # only basenames: the repository must not reveal the host filesystem layout
            "data_root": os.path.basename(str(args.data_root).rstrip("/\\")),
            "extra_root": (os.path.basename(str(args.extra_root).rstrip("/\\"))
                           if args.extra_root else None),
            "scan_file": os.path.basename(str(args.scan)),
            "git_commit_at_audit": _git_commit(),
            "elapsed_s": round(time.time() - t0, 1),
        },
    }
    audit["risks"] = _derive_risks(audit)
    audit["recommendations"] = _derive_recommendations(audit)

    report.dump_json(audit, out_dir / "dsr_data_audit.json")
    (out_dir / "DATA_AUDIT_REPORT.md").write_text(report.render_markdown(audit), encoding="utf-8")

    print(f"[audit] done in {audit['6_provenance']['elapsed_s']}s -> {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
