"""Assemble the anonymised textual manifests from the raw scan records.

Two products:

* **utterance-level manifest** (committed): one row per (speaker, block, prompt),
  i.e. one row per *utterance* with its 7 microphone replicates collapsed.
  This is the unit at which CER/WER is computed, so it is sufficient to
  recompute every downstream metric key-by-key without any audio.
* **file-level manifest** (local only, git-ignored): one row per wav file with
  its exact SHA256.  Regenerable from the dataset with
  ``python -m src.audits.scan_audio``; too large and too path-revealing for git.

Absolute server paths never enter either product: only the repo-relative audio
path and a salted anonymised speaker id are kept.
"""

from __future__ import annotations

from collections import defaultdict

from .common import cohort_of
from .uaspeech_meta import prompt_kind

# Reference microphone used for the single-channel evaluation view.
# M1 carries the synchronisation tone in the original 8-channel recordings and is
# not distributed; of the seven speech channels M5/M6/M7 are the only ones with
# complete coverage over every utterance, and M5 is chosen as the canonical
# evaluation channel (see DATA_AUDIT_REPORT.md §4.2).
REF_MIC_PREFERENCE = (5, 6, 7, 4, 3, 8, 2, 1)

MANIFEST_COLUMNS = [
    "utt_id", "spk_anon", "cohort", "group_id", "session_id", "block",
    "prompt_id", "prompt_kind", "word",
    "n_mics", "mics", "ref_mic", "bytes_ref", "sha256_ref",
    "dur_s", "dur_min", "dur_max",
    "snr_db", "silence_ratio", "peak_dbfs", "rms_db", "clip_ratio_max",
    "severity_band", "intelligibility_pct", "diagnosis", "motor_control",
]


def _pick_ref(recs):
    for mic in REF_MIC_PREFERENCE:
        for r in recs:
            if r["mic"] == mic:
                return r
    return min(recs, key=lambda r: r["mic"])


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def aggregate_utterances(file_records, word_tbl, speaker_tbl, anon_map) -> list:
    """Collapse file records into one dict per utterance."""
    ok = [r for r in file_records if not r.get("err")]
    groups: dict[tuple, list] = defaultdict(list)
    for r in ok:
        groups[(r["spk"], r["block"], r["prompt_id"])].append(r)

    rows = []
    for (spk, block, prompt_id), recs in groups.items():
        spk_anon = anon_map.get(spk, spk)
        meta = speaker_tbl.get(spk, {})
        cohort = cohort_of(spk)
        if meta:
            severity = meta.get("severity_band") or "unrated"
        else:
            severity = "control" if cohort == "control" else "unrated"
        ref = _pick_ref(recs)
        durs = [r["duration_s"] for r in recs if r.get("duration_s") is not None]
        word = word_tbl.get(prompt_id)
        # utt_id = <speaker>_<block>_<bare prompt code>; (spk, block, code) is unique by
        # construction, so the block is not repeated inside the code (no "B2_B2_UW73").
        code = recs[0].get("code", prompt_id)
        rows.append({
            "utt_id": f"{spk_anon}_{block}_{code}",
            "spk_anon": spk_anon,
            "cohort": cohort,
            "group_id": spk_anon,
            "session_id": f"{spk_anon}_{block}",
            "block": block,
            "prompt_id": prompt_id,
            "prompt_kind": prompt_kind(prompt_id),
            "word": word,
            "n_mics": len(recs),
            "mics": " ".join(str(m) for m in sorted(r["mic"] for r in recs)),
            "ref_mic": ref["mic"],
            "bytes_ref": ref.get("bytes"),
            "sha256_ref": ref.get("sha256"),
            "dur_s": _r(ref.get("duration_s")),
            "dur_min": _r(min(durs)) if durs else None,
            "dur_max": _r(max(durs)) if durs else None,
            "snr_db": _r(ref.get("snr_est_db"), 2),
            "silence_ratio": _r(ref.get("silence_ratio"), 4),
            "peak_dbfs": _r(ref.get("peak_dbfs"), 2),
            "rms_db": _r(ref.get("rms_dbfs"), 2),
            "clip_ratio_max": _r(max((r.get("clip_ratio") or 0.0) for r in recs), 6),
            "severity_band": severity,
            "intelligibility_pct": meta.get("intelligibility_pct"),
            "diagnosis": meta.get("diagnosis"),
            "motor_control": meta.get("motor_control"),
        })

    rows.sort(key=lambda r: (r["spk_anon"], r["block"], r["prompt_id"]))
    return rows


def write_csv_gz(rows, path, columns=None) -> int:
    """Write rows as a gzip CSV.  Returns the number of rows written."""
    import csv
    import gzip

    if not rows:
        raise ValueError("no rows to write")
    columns = columns or list(rows[0].keys())
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return len(rows)


FILE_COLUMNS = [
    "rel_path", "spk_anon", "cohort", "block", "prompt_id", "mic",
    "bytes", "sha256", "sr", "channels", "subtype", "dur_s",
    "peak_dbfs", "rms_dbfs", "clip_ratio", "snr_db", "silence_ratio", "err",
]


def write_file_manifest(file_records, audio_root, anon_map, path) -> int:
    """Write the full file-level manifest (LOCAL ONLY, never committed)."""
    import csv
    import gzip
    import os

    rows = []
    for r in sorted(file_records, key=lambda x: x["path"]):
        rel = os.path.relpath(r["path"], audio_root) if r.get("path") else None
        rows.append({
            "rel_path": rel,
            "spk_anon": anon_map.get(r.get("spk"), r.get("spk")),
            "cohort": cohort_of(r["spk"]) if r.get("spk") else None,
            "block": r.get("block"),
            "prompt_id": r.get("prompt_id"),
            "mic": r.get("mic"),
            "bytes": r.get("bytes"),
            "sha256": r.get("sha256"),
            "sr": r.get("sr"),
            "channels": r.get("channels"),
            "subtype": r.get("subtype"),
            "dur_s": _r(r.get("duration_s")),
            "peak_dbfs": _r(r.get("peak_dbfs"), 2),
            "rms_dbfs": _r(r.get("rms_dbfs"), 2),
            "clip_ratio": _r(r.get("clip_ratio"), 6),
            "snr_db": _r(r.get("snr_est_db"), 2),
            "silence_ratio": _r(r.get("silence_ratio"), 4),
            "err": r.get("err"),
        })
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FILE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in FILE_COLUMNS})
    return len(rows)
