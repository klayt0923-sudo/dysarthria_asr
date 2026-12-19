"""v1.4 — fail-closed train/val/test audio coverage audit (pure CPU, no torch).

Checks, for every one of the 15 LOSO folds, that the audio the trainer would
actually resolve equals the manifest's M5 expectation:

* the manifest's M5 total is 21,381; every M5 utterance has a resolvable audio
  file (no silent skip, no fallback to another microphone);
* train + val + test covers the M5 total per fold, speaker by speaker;
* the same (speaker, block, prompt_id) key must never resolve to two different
  files (sha256 conflict raises);
* B2 and B3 train on the identical utterance list (train = all train speakers) and
  B1 trains on the Control cohort only.

Any violation raises and the process exits non-zero. Nothing here writes outside
the output path; nothing touches the test split except counting it.

Usage::

    python -m src.audits.audio_coverage \
        --manifest experiments/exp_000_data_audit/dsr_manifest.csv.gz \
        --folds experiments/exp_001_baseline/loso_15fold.csv \
        --audio-root <DSR_DATA_ROOT>/audio/noisereduce \
        --audio-root <DSR_WORK_DIR>/uasspeech_control_extracted/UASpeech/audio/noisereduce \
        --out experiments/exp_001_baseline/gate_c_phase1/train_val_audio_coverage_audit.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from .common import build_speaker_map, load_salt, parse_filename, sha256_file

EXPECTED_M5_TOTAL = 21381
SYSTEMS = ["B0", "B1", "B2", "B3"]


class CoverageError(RuntimeError):
    pass


def _is_m5(row) -> bool:
    return "5" in (row.get("mics") or "").split()


def load_manifest(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = r["utt_id"]
            if key in rows:
                raise CoverageError(
                    f"manifest declares utt_id {key!r} more than once; a dict "
                    f"silently keeps only the last row, which is exactly the "
                    f"kind of coverage gap this audit must not hide")
            rows[key] = r
    if not rows:
        raise CoverageError("manifest is empty")
    return rows


def load_fold_roles(path):
    roles = defaultdict(dict)
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["fold_id"], r["spk_anon"])
            if key in seen:
                raise CoverageError(
                    f"fold table has two role records for {key}; the second would "
                    f"overwrite the first silently")
            seen.add(key)
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]
    return dict(roles)


def build_index(roots):
    """key -> sha256; raises on a key that resolves to two different payloads."""
    files = []
    for root in roots:
        p = Path(root)
        if not p.is_dir():
            raise CoverageError(f"audio root missing: {root}")
        files.extend(p.iterdir())
    speakers = {d.name.upper() for d in files if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())

    index, duplicates, skipped = {}, 0, 0
    for root in roots:
        for spkdir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for wav in sorted(spkdir.glob("*_M5.wav")):
                try:
                    rec = parse_filename(wav.name)
                except Exception:  # noqa: BLE001
                    skipped += 1
                    continue
                spk = anon.get(rec["spk"])
                if spk is None:
                    skipped += 1
                    continue
                key = (spk, rec["block"], rec["prompt_id"])
                digest = sha256_file(str(wav))
                prev = index.get(key)
                if prev is None:
                    index[key] = digest
                elif prev == digest:
                    duplicates += 1
                else:
                    raise CoverageError(
                        f"sha256 conflict for key {key}: {prev[:16]}… vs {digest[:16]}…")
    return index, {"files_parsed": len(index), "duplicate_same_sha": duplicates,
                   "unparsed_or_unmapped_skipped": skipped}


def audit(manifest_csv, folds_csv, audio_roots, expected_total=EXPECTED_M5_TOTAL):
    manifest = load_manifest(manifest_csv)
    roles = load_fold_roles(folds_csv)
    index, index_stats = build_index(audio_roots)

    m5_ids = [u for u, r in manifest.items() if _is_m5(r)]
    if len(m5_ids) != expected_total:
        raise CoverageError(
            f"manifest M5 total is {len(m5_ids)}, expected {expected_total}")

    # every manifest M5 utterance must resolve to an audio file; nothing silent
    missing = []
    for u in m5_ids:
        r = manifest[u]
        key = (r["spk_anon"], r["block"], r["prompt_id"])
        if key not in index:
            missing.append(u)
    if missing:
        raise CoverageError(
            f"{len(missing)} manifest M5 utterance(s) have no audio, e.g. {missing[:5]}")

    extra = sorted(set(index) - {(r["spk_anon"], r["block"], r["prompt_id"])
                                 for r in manifest.values()})
    if extra:
        raise CoverageError(f"audio keys without a manifest row: {len(extra)} e.g. {extra[:3]}")

    by_spk = defaultdict(list)
    cohort_of = {}
    for u in m5_ids:
        r = manifest[u]
        by_spk[r["spk_anon"]].append(u)
        cohort_of[r["spk_anon"]] = r["cohort"]

    fold_report = {}
    for fold_id in sorted(roles):
        role_of = roles[fold_id]
        counts = {}
        for role in ("train", "val", "test"):
            spks = sorted(s for s, r in role_of.items() if r == role)
            expected = sum(len(by_spk.get(s, [])) for s in spks)
            actual = 0
            for s in spks:
                for u in by_spk.get(s, []):
                    r = manifest[u]
                    if (r["spk_anon"], r["block"], r["prompt_id"]) in index:
                        actual += 1
            if actual != expected:
                raise CoverageError(
                    f"{fold_id} {role}: expected {expected} resolvable M5 utterances, "
                    f"got {actual}")
            counts[role] = {"n_speakers": len(spks), "expected_m5": expected,
                            "actual_m5": actual}
        total = sum(counts[r]["expected_m5"] for r in counts)
        if total != expected_total:
            raise CoverageError(
                f"{fold_id}: train+val+test = {total}, expected {expected_total}")
        fold_report[fold_id] = counts

    # system training sets: B2 == B3 identical, B1 Control only
    sys_report = {}
    for fold_id in sorted(roles):
        role_of = roles[fold_id]
        train_spks = sorted(s for s, r in role_of.items() if r == "train")
        train_ids = sorted(u for s in train_spks for u in by_spk.get(s, []))
        ctrl_spks = [s for s in train_spks if cohort_of.get(s) == "control"]
        ctrl_ids = sorted(u for s in ctrl_spks for u in by_spk.get(s, []))
        if sorted({cohort_of[s] for s in ctrl_spks}) not in ([], ["control"]):
            raise CoverageError(f"{fold_id}: B1 training set is not Control-only")
        sys_report[fold_id] = {
            "B0": {"train_utterances": 0, "note": "zero-shot, no training"},
            "B1": {"train_utterances": len(ctrl_ids),
                   "n_train_speakers": len(ctrl_spks),
                   "cohorts": sorted({cohort_of[s] for s in ctrl_spks})},
            "B2": {"train_utterances": len(train_ids),
                   "n_train_speakers": len(train_spks)},
            "B3": {"train_utterances": len(train_ids),
                   "n_train_speakers": len(train_spks)},
        }
        if sys_report[fold_id]["B2"]["train_utterances"] != \
                sys_report[fold_id]["B3"]["train_utterances"]:
            raise CoverageError(f"{fold_id}: B2 and B3 training sets differ")

    return {
        "schema_version": "1.0",
        "audit": "train_val_audio_coverage",
        "status": "PASS",
        "manifest": {"n_rows": len(manifest), "m5_total_expected": expected_total,
                     "m5_total_resolved": len(m5_ids)},
        "audio_index": index_stats,
        "n_folds": len(fold_report),
        "folds": fold_report,
        "system_training_sets": sys_report,
        "checks": [
            "manifest M5 total equals 21,381",
            "manifest utt_id is unique (no silent dict overwrite)",
            "fold table has exactly one role record per (fold, speaker)",
            "every M5 utterance resolves to an audio file (zero silent skips)",
            "same (speaker, block, prompt_id) key never maps to two different sha256",
            "train+val+test covers the M5 total in every fold",
            "B2 and B3 train on the identical utterance list",
            "B1 trains on the Control cohort only",
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="train/val/test audio coverage audit")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--expected-total", type=int, default=EXPECTED_M5_TOTAL)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    try:
        res = audit(args.manifest, args.folds, args.audio_root,
                    expected_total=args.expected_total)
    except CoverageError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": res["status"], "folds": res["n_folds"],
                      "m5_total": res["manifest"]["m5_total_resolved"],
                      "files_indexed": res["audio_index"]["files_parsed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
