"""Recompute EXP001 metrics from ``predictions.jsonl.gz`` alone.

This is the B-6 contract made executable: given the prediction file and the
committed fold table, this module reproduces every headline number **without the
model, without the audio and without the weights**.

It imports :mod:`src.eval.dsr_metrics` (the frozen implementation) and nothing
that touches torch.

Usage
-----
    python -m src.eval.recompute \
        --preds  <WORK_DIR>/smoke_exp001/predictions_smoke.jsonl.gz \
        --folds  experiments/exp_001_baseline/loso_15fold.csv \
        --fold   fold_00 \
        --lexicon-words experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
        --lexicon-id uaspeech_full_449 \
        --out    <WORK_DIR>/smoke_exp001/recomputed.json

The fold table is what maps a speaker to ``val`` / ``test``; predictions do not
declare their own split, so a metric can never be produced by trusting a
self-declared field.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from . import dsr_metrics as M


# ---------------------------------------------------------------------------
def load_predictions(path) -> list:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_role_map(folds_csv, fold_id: str) -> dict:
    """speaker -> 'train' | 'val' | 'test' for one fold."""
    roles = {}
    with open(folds_csv, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["fold_id"] == fold_id:
                roles[row["spk_anon"]] = row["role"]
    if not roles:
        raise ValueError(f"fold {fold_id!r} not found in {folds_csv}")
    return roles


def load_lexicon_words(path) -> list:
    """Read the committed vocabulary table (word column)."""
    p = Path(path)
    if p.suffix == ".gz":
        fh = gzip.open(p, "rt", encoding="utf-8")
    else:
        fh = open(p, "r", encoding="utf-8")
    with fh:
        return sorted({r["word"].strip().lower() for r in csv.DictReader(fh) if r.get("word")})


# ---------------------------------------------------------------------------
def metrics_for_rows(rows, lexicon_id, lexicon_words) -> dict:
    """All headline metrics for one system on one set of rows."""
    char_agg = M.aggregate_by_speaker(rows, "char")
    word_agg = M.aggregate_by_speaker(rows, "word")
    cer_rates = M.speaker_rates(char_agg)
    wer_rates = M.speaker_rates(word_agg)

    out = {
        "n_utterances": len(rows),
        "n_speakers": len(cer_rates),
        "macro_speaker_cer": M.macro_mean(cer_rates),
        "macro_speaker_wer": M.macro_mean(wer_rates),
        "pooled_cer": M.pooled_rate(char_agg),
        "pooled_wer": M.pooled_rate(word_agg),
        "per_speaker_wer": {k: round(v, 6) for k, v in sorted(wer_rates.items())},
    }
    try:
        out["closed_lexicon"] = M.closed_lexicon_word_accuracy(
            rows, lexicon_id, lexicon_words, strict=True)
    except ValueError as exc:
        out["closed_lexicon"] = {"error": str(exc)}
    return out


def severity_buckets(rows, lexicon_id, lexicon_words) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r.get("severity_band") or "unrated"].append(r)
    out = {}
    for sev, sub in sorted(by.items()):
        agg = M.aggregate_by_speaker(sub, "word")
        out[sev] = {
            "n_utterances": len(sub),
            "n_speakers": len(agg),
            "macro_speaker_wer": M.macro_mean(M.speaker_rates(agg)),
            "pooled_wer": M.pooled_rate(agg),
        }
    return out


def recompute(preds_path, folds_csv, fold_id, lexicon_id, lexicon_words,
              expect_test_speakers: int = 1) -> dict:
    rows = load_predictions(preds_path)
    roles = load_role_map(folds_csv, fold_id)

    # P2: every prediction must declare the lexicon the run was configured with.
    declared = sorted({r.get("lexicon_id") for r in rows})
    if declared != [lexicon_id]:
        raise ValueError(
            f"predictions declare lexicon_id {declared} but the recompute was asked "
            f"for {lexicon_id!r}; mixing the two protocols is not allowed")

    by_system = defaultdict(list)
    for r in rows:
        by_system[r["system"]].append(r)

    # P2: verify the lexicon against its frozen content fingerprint up front.
    fp = M.verify_lexicon(lexicon_id, lexicon_words)

    result = {
        "source": Path(preds_path).name,
        "fold_id": fold_id,
        "lexicon_id": lexicon_id,
        "lexicon_fingerprint": fp,
        "n_prediction_rows": len(rows),
        "systems": {},
    }

    test_speakers = set()
    for system in sorted(by_system):
        sys_rows = by_system[system]
        splits = {
            "val": [r for r in sys_rows if roles.get(r["spk_anon"]) == "val"],
            "test": [r for r in sys_rows if roles.get(r["spk_anon"]) == "test"],
        }
        entry = {}
        for split, sub in splits.items():
            if not sub:
                continue
            entry[split] = metrics_for_rows(sub, lexicon_id, lexicon_words)
            entry[split]["severity_buckets"] = severity_buckets(sub, lexicon_id, lexicon_words)
            speakers = sorted({r["spk_anon"] for r in sub})
            entry[split]["n_test_speakers" if split == "test" else "n_val_speakers"] = len(speakers)
            if split == "test":
                test_speakers |= set(speakers)
        result["systems"][system] = entry

    # P3: the outer test set must contain exactly the expected number of patients.
    if expect_test_speakers and len(test_speakers) != expect_test_speakers:
        raise ValueError(
            f"outer test set covers {len(test_speakers)} speaker(s) "
            f"({sorted(test_speakers)}), expected {expect_test_speakers}")

    # P3: fail-closed pairing across every pair of systems, per split.
    pairing = []
    systems = sorted(by_system)
    for split in ("val", "test"):
        for i in range(len(systems)):
            for j in range(i + 1, len(systems)):
                a = [r for r in by_system[systems[i]] if roles.get(r["spk_anon"]) == split]
                b = [r for r in by_system[systems[j]] if roles.get(r["spk_anon"]) == split]
                if not a or not b:
                    continue
                n_spk = len({r["spk_anon"] for r in a})
                try:
                    chk = M.verified_paired_diffs(a, b, expect_speakers=n_spk, kind="word")
                    pairing.append({
                        "split": split, "a": systems[i], "b": systems[j],
                        "status": "PASS", "n_utterances": chk["n_utterances"],
                        "n_speakers": chk["n_speakers"],
                    })
                except ValueError as exc:
                    pairing.append({
                        "split": split, "a": systems[i], "b": systems[j],
                        "status": "FAIL", "error": str(exc),
                    })
    result["pairing_integrity"] = {
        "policy": ("fail-closed: identical utt_id sets, no duplicates, identical "
                   "ref_text/ref_norm, edits recomputed from text"),
        "checks": pairing,
        "all_passed": all(p["status"] == "PASS" for p in pairing) and bool(pairing),
    }
    if not result["pairing_integrity"]["all_passed"]:
        raise ValueError(f"pairing integrity failed: "
                         f"{[p for p in pairing if p['status'] != 'PASS'][:3]}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Recompute EXP001 metrics from predictions")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--lexicon-id", default="uaspeech_full_449")
    ap.add_argument("--lexicon-words", required=True)
    ap.add_argument("--expect-test-speakers", type=int, default=1,
                    help="exact number of outer test speakers (Gate B=1, Gate C=15)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    words = load_lexicon_words(args.lexicon_words)
    res = recompute(args.preds, args.folds, args.fold, args.lexicon_id, words,
                    expect_test_speakers=args.expect_test_speakers)

    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
