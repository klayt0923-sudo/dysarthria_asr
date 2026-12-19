"""C0-3 — full 15-fold fail-closed recomputation.

Recomputes every metric from ``ref_text`` / ``hyp_text`` / ``hyp_text_closed``
alone and **refuses to trust cached derived fields**. If any cached
``ref_norm``, ``hyp_norm``, ``hyp_closed_norm``, ``edits_char`` or ``edits_word``
disagrees with what the text produces, the run fails instead of quietly using
either value.

Coverage is asserted structurally:

* exactly the four systems ``B0 B1 B2 B3``,
* exactly the expected folds,
* every system covering the expected number of unique outer-test utterances,
* each fold's test rows belonging *only* to that fold's test speakers,
* no duplicate ``(system, seed, fold_id, utt_id)``.

Usage::

    python -m src.eval.recompute_full_loso \
        --preds <EXTERNAL>/exp001_gate_c_phase1/predictions_seed42.jsonl.gz \
        --folds experiments/exp_001_baseline/loso_15fold.csv \
        --manifest experiments/exp_000_data_audit/dsr_manifest.csv.gz \
        --vocab experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
        --schema experiments/exp_001_baseline/predictions_schema.json \
        --fold fold_00          # optional preview mode for Stage C1
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from . import dsr_metrics as M
from .recompute import load_lexicon_words

SYSTEMS = ["B0", "B1", "B2", "B3"]
PROTOCOL_ID = "loso_15fold_v1_1"
EXPECTED_N_FOLDS = 15
DEFAULT_SCHEMA = (Path(__file__).resolve().parents[2] / "experiments"
                  / "exp_001_baseline" / "predictions_schema.json")

REQUIRED_FIELDS = (
    "experiment_id", "protocol_id", "system", "model_id", "decoder_id",
    "decoder_id_closed", "lexicon_id", "normalizer", "seed", "fold_id", "utt_id",
    "spk_anon", "cohort", "severity_band", "block", "prompt_id", "prompt_kind",
    "word_length_chars", "mic", "ref_text", "hyp_text", "hyp_text_closed",
    "ref_norm", "hyp_norm", "hyp_closed_norm", "n_ref_chars", "n_ref_words",
    "edits_char", "edits_word", "closed_exact_match",
)

ENUMS = {
    "protocol_id": {"loso_15fold_v1_1", "block2_ctest_pbdsr2024"},
    "lexicon_id": {"uaspeech_full_449", "uaspeech_canonical_155"},
    "model_id": {"openai/whisper-small.en"},
    "decoder_id": {"greedy_open_v1"},
    "decoder_id_closed": {"prefix_tree_closed_v1"},
    "cohort": {"control", "dysarthric"},
    "mic": {5},
}


class RecomputeError(RuntimeError):
    """Raised for any structural or consistency violation (fail-closed)."""


def _read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RecomputeError(f"{path}:{lineno}: invalid JSON ({exc})") from exc


def load_fold_roles(folds_csv):
    roles = defaultdict(dict)
    with open(folds_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]
    if not roles:
        raise RecomputeError("fold table is empty")
    return dict(roles)


def count_m5_by_speaker(manifest_csv):
    counts = defaultdict(int)
    with gzip.open(manifest_csv, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "5" in (r.get("mics") or "").split():
                counts[r["spk_anon"]] += 1
    return dict(counts)


def _check_schema_fields(row):
    missing = [f for f in REQUIRED_FIELDS if f not in row]
    if missing:
        raise RecomputeError(f"row {row.get('utt_id')!r} missing field(s): {missing}")
    for field, allowed in ENUMS.items():
        if row[field] not in allowed:
            raise RecomputeError(
                f"row {row['utt_id']!r}: {field}={row[field]!r} not in {sorted(allowed)}")
    if not isinstance(row["seed"], int):
        raise RecomputeError(f"row {row['utt_id']!r}: seed must be an int")


def _load_validator(schema_path):
    """Build a Draft 2020-12 validator from the committed prediction schema.

    v1.4: real JSON Schema validation is mandatory. A missing schema or a missing
    ``jsonschema`` package is an error, never a silent skip.
    """
    path = Path(schema_path) if schema_path else DEFAULT_SCHEMA
    if not path.exists():
        raise RecomputeError(f"prediction schema not found: {path}")
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:  # pragma: no cover - env guard
        raise RecomputeError("jsonschema is required for schema validation") from exc
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RecomputeError(f"prediction schema is not valid JSON: {exc}") from exc
    try:
        return Draft202012Validator(schema)
    except Exception as exc:  # noqa: BLE001
        raise RecomputeError(f"invalid JSON schema: {exc}") from exc


def _validate_row(validator, row):
    errors = sorted(validator.iter_errors(row), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        where = "/".join(str(p) for p in first.path) or "<row>"
        raise RecomputeError(
            f"row {row.get('utt_id')!r} violates the prediction schema at "
            f"{where}: {first.message}")


def _recheck_row(row, lexicon_norm):
    """Recompute every derived field from raw text; fail on any disagreement."""
    rn = M.dsr_normalize(row["ref_text"])
    hn = M.dsr_normalize(row["hyp_text"])
    hcn = M.dsr_normalize(row["hyp_text_closed"])

    problems = []
    if rn != row["ref_norm"]:
        problems.append(f"ref_norm cached={row['ref_norm']!r} recomputed={rn!r}")
    if hn != row["hyp_norm"]:
        problems.append(f"hyp_norm cached={row['hyp_norm']!r} recomputed={hn!r}")
    if hcn != row["hyp_closed_norm"]:
        problems.append(
            f"hyp_closed_norm cached={row['hyp_closed_norm']!r} recomputed={hcn!r}")

    ec, nc = M.cer_counts(rn, hn)
    ew, nw = M.wer_counts(rn, hn)
    if int(row["edits_char"]) != ec:
        problems.append(f"edits_char cached={row['edits_char']} recomputed={ec}")
    if int(row["n_ref_chars"]) != nc:
        problems.append(f"n_ref_chars cached={row['n_ref_chars']} recomputed={nc}")
    if int(row["edits_word"]) != ew:
        problems.append(f"edits_word cached={row['edits_word']} recomputed={ew}")
    if int(row["n_ref_words"]) != nw:
        problems.append(f"n_ref_words cached={row['n_ref_words']} recomputed={nw}")
    if bool(row["closed_exact_match"]) != (hcn == rn):
        problems.append("closed_exact_match disagrees with the text")
    if hcn and hcn not in lexicon_norm:
        problems.append(f"closed hypothesis {hcn!r} outside the declared lexicon")

    if problems:
        raise RecomputeError(
            f"{row['system']}/{row['fold_id']}/{row['utt_id']}: " + "; ".join(problems))

    return {"spk_anon": row["spk_anon"], "system": row["system"],
            "fold_id": row["fold_id"], "utt_id": row["utt_id"],
            "ref_norm": rn, "hyp_norm": hn, "hyp_closed_norm": hcn,
            "edits_char": ec, "n_ref_chars": nc, "edits_word": ew, "n_ref_words": nw}


def recompute_full(pred_paths, folds_csv, manifest_csv, vocab_path,
                   expect_total=None, only_fold=None, systems=None,
                   verify_lexicon_fingerprint: bool = True,
                   schema_path=None, expect_seed=None) -> dict:
    """Recompute everything from text and fail closed on any inconsistency.

    ``verify_lexicon_fingerprint`` exists only so synthetic unit tests can use a
    toy lexicon; every production call leaves it True.
    """
    systems = list(systems) if systems else list(SYSTEMS)
    validator = _load_validator(schema_path)
    words = load_lexicon_words(vocab_path)
    lexicon_norm = {M.dsr_normalize(w) for w in words}
    if verify_lexicon_fingerprint:
        try:
            fingerprint = M.verify_lexicon("uaspeech_full_449", words)
        except ValueError as exc:
            raise RecomputeError(f"lexicon fingerprint check failed: {exc}") from exc
    else:
        fingerprint = {"verified": False}

    roles = load_fold_roles(folds_csv)
    per_speaker = count_m5_by_speaker(manifest_csv)
    expected_folds = sorted(roles) if only_fold is None else [only_fold]
    missing_folds = [f for f in expected_folds if f not in roles]
    if missing_folds:
        raise RecomputeError(f"unknown fold(s): {missing_folds}")
    if only_fold is None and len(expected_folds) != EXPECTED_N_FOLDS:
        raise RecomputeError(
            f"fold table carries {len(expected_folds)} folds, expected "
            f"{EXPECTED_N_FOLDS}")

    seen = set()
    rows_per_system = defaultdict(set)
    rows_per_fold = defaultdict(int)
    spk_per_fold = defaultdict(set)
    kept = []

    for path in pred_paths:
        for row in _read_jsonl(path):
            _validate_row(validator, row)
            _check_schema_fields(row)
            if row["protocol_id"] != PROTOCOL_ID:
                raise RecomputeError(
                    f"row {row['utt_id']!r} declares protocol_id "
                    f"{row['protocol_id']!r}; this run is {PROTOCOL_ID!r}")
            if expect_seed is not None and int(row["seed"]) != int(expect_seed):
                raise RecomputeError(
                    f"row {row['utt_id']!r} has seed {row['seed']!r}; this run "
                    f"expects seed {expect_seed}")
            if only_fold and row["fold_id"] != only_fold:
                continue
            key = (row["system"], row["seed"], row["fold_id"], row["utt_id"])
            if key in seen:
                raise RecomputeError(f"duplicate prediction row {key}")
            seen.add(key)
            if row["system"] not in systems:
                raise RecomputeError(f"unexpected system {row['system']!r}")
            if row["lexicon_id"] != "uaspeech_full_449":
                raise RecomputeError(
                    f"row declares lexicon_id {row['lexicon_id']!r} but this run is "
                    f"uaspeech_full_449; the two protocols must never be mixed")
            kept.append(_recheck_row(row, lexicon_norm))
            rows_per_system[row["system"]].add(row["utt_id"])
            rows_per_fold[(row["system"], row["fold_id"])] += 1
            spk_per_fold[row["fold_id"]].add(row["spk_anon"])

    if not kept:
        raise RecomputeError("no prediction rows found")

    # ---- structural coverage -------------------------------------------
    got_systems = sorted({r["system"] for r in kept})
    if got_systems != sorted(systems):
        raise RecomputeError(f"systems present {got_systems} != expected {sorted(systems)}")

    got_folds = sorted({r["fold_id"] for r in kept})
    # v1.4: all 15 folds are required unconditionally; no --expect-total opt-out.
    if only_fold is None:
        missing = sorted(set(expected_folds) - set(got_folds))
        extra = sorted(set(got_folds) - set(expected_folds))
        if missing or extra:
            raise RecomputeError(
                f"fold coverage mismatch: missing={missing} unexpected={extra}")
    for system in systems:
        for fold in expected_folds:
            if (system, fold) not in rows_per_fold:
                raise RecomputeError(f"{system}: fold {fold} has no prediction rows")

    # every fold's test rows must belong exclusively to that fold's test speakers
    for fold, spks in spk_per_fold.items():
        allowed = {s for s, role in roles[fold].items() if role == "test"}
        if spks != allowed:
            raise RecomputeError(
                f"{fold}: test rows cover {sorted(spks)} but the fold's test "
                f"speaker(s) are {sorted(allowed)}")

    # per-fold expected utterance counts, derived from the manifest
    expected_counts = {f: sum(per_speaker.get(s, 0) for s, role in roles[f].items()
                              if role == "test") for f in got_folds}
    for (system, fold), n in rows_per_fold.items():
        if n != expected_counts[fold]:
            raise RecomputeError(
                f"{system}/{fold}: {n} predictions but the manifest has "
                f"{expected_counts[fold]} M5 utterances for that speaker")

    total_expected = sum(expected_counts.values())
    for system in systems:
        got = len(rows_per_system[system])
        if got != total_expected:
            raise RecomputeError(
                f"{system}: {got} unique test utterances, expected {total_expected}")
    grand = sum(len(v) for v in rows_per_system.values())
    if expect_total is not None and grand != expect_total:
        raise RecomputeError(f"total rows {grand} != expected {expect_total}")

    # ---- metrics --------------------------------------------------------
    metrics = {}
    for system in systems:
        sub = [r for r in kept if r["system"] == system]
        agg_w = M.aggregate_by_speaker(sub, "word")
        agg_c = M.aggregate_by_speaker(sub, "char")
        per_fold = {}
        for fold in got_folds:
            fs = [r for r in sub if r["fold_id"] == fold]
            per_fold[fold] = {
                "macro_speaker_wer": M.macro_mean(M.speaker_rates(
                    M.aggregate_by_speaker(fs, "word"))),
                "macro_speaker_cer": M.macro_mean(M.speaker_rates(
                    M.aggregate_by_speaker(fs, "char"))),
                "n_utterances": len(fs),
            }
        closed = M.closed_lexicon_word_accuracy(
            sub, "uaspeech_full_449", words, strict=True,
            verify=verify_lexicon_fingerprint)
        metrics[system] = {
            "macro_speaker_wer": M.macro_mean(M.speaker_rates(agg_w)),
            "macro_speaker_cer": M.macro_mean(M.speaker_rates(agg_c)),
            "pooled_wer": M.pooled_rate(agg_w),
            "pooled_cer": M.pooled_rate(agg_c),
            "closed_lexicon": closed,
            "n_utterances": len(sub),
            "n_speakers": len(agg_w),
            "per_fold": per_fold,
        }

    return {
        "status": "PASS",
        "folds": got_folds,
        "systems": got_systems,
        "n_rows": len(kept),
        "n_expected_total": grand,
        "n_unique_per_system": {s: len(rows_per_system[s]) for s in systems},
        "expected_per_fold": expected_counts,
        "lexicon_fingerprint": fingerprint,
        "edits_recomputed_from_text": True,
        "cached_fields_trusted": False,
        "metrics": metrics,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C0-3 full LOSO recomputation")
    ap.add_argument("--preds", action="append", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--fold", default=None, help="preview mode: single fold only")
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    ap.add_argument("--expect-total", type=int, default=None)
    ap.add_argument("--expect-seed", type=int, default=None,
                    help="v1.5: reject any row whose seed differs (Phase 1 = 42)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    try:
        res = recompute_full(args.preds, args.folds, args.manifest, args.vocab,
                             expect_total=args.expect_total, only_fold=args.fold,
                             systems=tuple(args.systems), schema_path=args.schema,
                             expect_seed=args.expect_seed)
    except RecomputeError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 2

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print(json.dumps({"status": res["status"], "folds": len(res["folds"]),
                      "rows": res["n_rows"],
                      "per_system": {k: round(v["macro_speaker_wer"], 4)
                                     for k, v in res["metrics"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
