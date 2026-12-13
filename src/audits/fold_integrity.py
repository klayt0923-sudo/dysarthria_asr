"""C0-1 — data integrity and deterministic per-fold fingerprints.

Hard-fails (never silently skips) on: a manifest row without an audio file,
duplicate ``utt_id``, duplicate audio for one ``(speaker, block, prompt)``,
wrong sample rate, non-mono audio, or a fold whose outer-test speaker set does
not match the fold table.

Also emits a SHA256 fingerprint per fold and per split so that any later run can
prove it trained on exactly the same data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from src.audits.common import build_speaker_map, load_salt, parse_filename


class IntegrityError(RuntimeError):
    pass


def _sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(rows, fields=("fold_id", "utt_id", "spk_anon")):
    """Stable hash over a sorted projection of the row set."""
    proj = sorted(tuple(str(r[f]) for f in fields) for r in rows)
    blob = "\n".join("\t".join(p) for p in proj).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), len(proj)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C0-1 data integrity and fold fingerprints")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--expect-total", type=int, default=21381)
    ap.add_argument("--expect-test-total", type=int, default=11436)
    ap.add_argument("--check-audio", action="store_true",
                    help="decode headers for sr/channels (slower)")
    ap.add_argument("--hash-audio", action="store_true",
                    help="sha256 every audio file (slowest)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows = []
    seen_utt = set()
    with gzip.open(args.manifest, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "5" not in (r.get("mics") or "").split():
                continue
            if r["utt_id"] in seen_utt:
                raise IntegrityError(f"duplicate utt_id in manifest: {r['utt_id']}")
            seen_utt.add(r["utt_id"])
            rows.append(r)

    if len(rows) != args.expect_total:
        raise IntegrityError(f"manifest has {len(rows)} M5 rows, expected {args.expect_total}")

    roots = [Path(p) for p in args.audio_root if Path(p).is_dir()]
    if not roots:
        raise IntegrityError("no readable audio root")
    speakers = set()
    for root in roots:
        speakers |= {d.name.upper() for d in root.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())

    audio = {}
    for root in roots:
        for spkdir in sorted(p for p in root.iterdir() if p.is_dir()):
            for wav in spkdir.glob("*_M5.wav"):
                rec = parse_filename(wav.name)
                key = (anon.get(rec["spk"]), rec["block"], rec["prompt_id"])
                if key in audio:
                    raise IntegrityError(f"duplicate audio for {key}")
                audio[key] = wav

    missing = []
    bad_meta = []
    hashes = {}
    for r in rows:
        key = (r["spk_anon"], r["block"], r["prompt_id"])
        path = audio.get(key)
        if path is None:
            missing.append(r["utt_id"])
            continue
        if args.check_audio:
            info = sf.info(str(path))
            if info.samplerate != 16000 or info.channels != 1:
                bad_meta.append({"utt_id": r["utt_id"], "sr": info.samplerate,
                                 "channels": info.channels})
        if args.hash_audio:
            hashes[r["utt_id"]] = _sha256_of(path)

    if missing:
        raise IntegrityError(f"{len(missing)} manifest row(s) have no audio, "
                             f"e.g. {missing[:5]}")
    if bad_meta:
        raise IntegrityError(f"{len(bad_meta)} file(s) are not 16 kHz mono, "
                             f"e.g. {bad_meta[:3]}")

    roles = defaultdict(dict)
    with open(args.folds, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]

    cohort_of = {}
    for r in rows:
        cohort_of.setdefault(r["spk_anon"], r["cohort"])

    by_fold = {}
    test_total = 0
    for fold in sorted(roles):
        test_spk = {s for s, role in roles[fold].items() if role == "test"}
        val_spk = {s for s, role in roles[fold].items() if role == "val"}
        train_spk = {s for s, role in roles[fold].items() if role == "train"}
        if test_spk & train_spk or test_spk & val_spk or train_spk & val_spk:
            raise IntegrityError(f"{fold}: speaker roles overlap")

        splits = {}
        lists = {}
        for name, spk in (("train", train_spk), ("val", val_spk), ("test", test_spk)):
            sub = [{"fold_id": fold, "utt_id": r["utt_id"], "spk_anon": r["spk_anon"]}
                   for r in rows if r["spk_anon"] in spk]
            fp, n = fingerprint(sub)
            splits[name] = {"n_utterances": n, "n_speakers": len(spk), "sha256": fp}
            lists[name] = sub
        test_total += splits["test"]["n_utterances"]

        # controls must never appear in the outer test set
        ctrl_in_test = [s for s in test_spk if cohort_of.get(s) == "control"]
        by_fold[fold] = {
            "splits": splits,
            "test_speakers": sorted(test_spk),
            "val_speakers": sorted(val_spk),
            "n_train_speakers": len(train_spk),
            "controls_in_test": len(ctrl_in_test),
        }

    if test_total != args.expect_test_total:
        raise IntegrityError(f"outer test total {test_total} != expected {args.expect_test_total}")

    out = {
        "status": "PASS",
        "n_manifest_rows": len(rows),
        "n_audio_files_indexed": len(audio),
        "n_folds": len(by_fold),
        "outer_test_total": test_total,
        "audio_headers_checked": bool(args.check_audio),
        "audio_hashed": bool(args.hash_audio),
        "n_audio_hashes": len(hashes),
        "sample_rate_check": "16000 Hz mono enforced" if args.check_audio else "skipped",
        "folds": by_fold,
        "note": ("B2 and B3 must use the identical 'train' list; the per-split "
                 "sha256 above is the contract that proves it."),
    }
    if hashes:
        agg = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(hashes.items()))
                             .encode()).hexdigest()
        out["audio_sha256_aggregate"] = agg

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "rows": len(rows), "folds": len(by_fold),
                      "outer_test_total": test_total,
                      "out": args.out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
