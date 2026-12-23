#!/usr/bin/env python3
"""Package the private Kaggle dataset bundles for EXP003 D1 (pure CPU).

Usage (on a host that has the audio and the frozen model; no path is hard-coded):

  python scripts/kaggle/package_dataset.py \
      --manifest experiments/exp_000_data_audit/dsr_manifest.csv.gz \
      --audio-root <UASpeech audio root> --audio-root <control audio root> \
      --model-dir <whisper-small.en dir> --out-dir <staging dir> \
      --kaggle-user <kaggle username> --expected-m5 21381

Ouputs (in --out-dir):
  uaspeech_m5.tar.bin       uncompressed tar, EXACTLY the 21,381 manifest M5 wavs
  whisper_small_en.tar.bin  uncompressed tar of the frozen model directory
  bundle_manifest.json      file counts + sha256 of the two .tar.bin only
  dataset-metadata.json     private Kaggle dataset metadata (id <user>/<slug>)
  anon_salt.txt             speaker anonymisation salt (private, needed by D1)

Fail-closed: the M5 manifest count must equal --expected-m5, every M5 utterance
must resolve to exactly one audio file whose sha256 matches the manifest
``sha256_ref``, and no file may be missing. The .tar.bin suffix is deliberate:
Kaggle does not auto-expand it, so 21k audio files stay inside one blob.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.audits.common import build_speaker_map, load_salt, parse_filename, sha256_file  # noqa: E402

SLUG = "dsr-uaspeech-m5-private"


class BundleError(RuntimeError):
    pass


def _is_m5(row) -> bool:
    return "5" in (row.get("mics") or "").split()


def load_manifest(path) -> dict:
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["utt_id"] in rows:
                raise BundleError(f"manifest utt_id duplicated: {r['utt_id']!r}")
            rows[r["utt_id"]] = r
    if not rows:
        raise BundleError("manifest is empty")
    return rows


def index_audio(roots) -> dict:
    """(real_speaker, block, prompt_id) -> wav path; duplicate keys with a
    different path raise."""
    idx = {}
    for root in roots:
        p = Path(root)
        if not p.is_dir():
            raise BundleError(f"audio root missing: {root}")
        for spkdir in sorted(x for x in p.iterdir() if x.is_dir()):
            for wav in sorted(spkdir.glob("*_M5.wav")):
                try:
                    rec = parse_filename(wav.name)
                except Exception:  # noqa: BLE001
                    continue
                key = (rec["spk"].upper(), rec["block"], rec["prompt_id"])
                if key in idx and idx[key] != wav:
                    raise BundleError(f"duplicate audio key {key}: {idx[key]} vs {wav}")
                idx[key] = wav
    return idx


def build_audio_tar(manifest, roots, out_path, expected_m5: int, salt: str):
    m5 = {u: r for u, r in manifest.items() if _is_m5(r)}
    if len(m5) != int(expected_m5):
        raise BundleError(f"manifest M5 count {len(m5)} != expected {expected_m5}")
    idx = index_audio(roots)
    speakers = sorted({d.name.upper() for root in roots
                       for d in Path(root).iterdir() if d.is_dir()})
    anon = build_speaker_map(speakers, salt)
    inv = {v: k for k, v in anon.items()}
    out = Path(out_path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    n = 0
    seen = set()
    with tarfile.open(tmp, "w") as tf:          # uncompressed tar
        for utt in sorted(m5):
            r = m5[utt]
            real = inv.get(r["spk_anon"])
            if real is None:
                raise BundleError(f"{utt}: speaker {r['spk_anon']} not in audio roots")
            wav = idx.get((real, r["block"], r["prompt_id"]))
            if wav is None:
                raise BundleError(f"{utt}: no audio file for ({real}, {r['block']}, "
                                  f"{r['prompt_id']})")
            ref = (r.get("sha256_ref") or "").strip()
            if ref and sha256_file(str(wav)) != ref:
                raise BundleError(f"{utt}: sha256 mismatch with manifest sha256_ref")
            arc = f"audio/{wav.parent.name}/{wav.name}"
            if arc in seen:
                raise BundleError(f"duplicate archive member {arc}")
            seen.add(arc)
            tf.add(str(wav), arcname=arc, recursive=False)
            n += 1
    if n != int(expected_m5):
        raise BundleError(f"packed {n} audio files, expected {expected_m5}")
    os.replace(tmp, out)
    return n, len(seen)


def build_model_tar(model_dir, out_path):
    model = Path(model_dir)
    if not model.is_dir():
        raise BundleError(f"model dir missing: {model}")
    files = sorted(p for p in model.rglob("*") if p.is_file())
    if not files:
        raise BundleError("model dir is empty")
    out = Path(out_path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for p in files:
            arc = f"{model.name}/{p.relative_to(model).as_posix()}"
            tf.add(str(p), arcname=arc, recursive=False)
    os.replace(tmp, out)
    return len(files)


def write_bundle_manifest(out_dir, audio_tar, model_tar, n_audio, n_model):
    payload = {
        "schema_version": "1.0",
        "dataset": SLUG,
        "n_audio_files": int(n_audio),
        "n_model_files": int(n_model),
        "tar_bin": {
            Path(audio_tar).name: {"sha256": sha256_file(str(audio_tar))},
            Path(model_tar).name: {"sha256": sha256_file(str(model_tar))},
        },
    }
    (Path(out_dir) / "bundle_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def write_dataset_metadata(out_dir, kaggle_user):
    if not kaggle_user:
        raise BundleError("--kaggle-user is required to build dataset-metadata.json")
    meta = {
        "title": "DSR UASpeech M5 private bundle",
        "id": f"{kaggle_user}/{SLUG}",
        "licenses": [{"name": "other"}],
    }
    (Path(out_dir) / "dataset-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--kaggle-user", required=True)
    ap.add_argument("--expected-m5", type=int, default=21381)
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    salt = load_salt()
    audio_tar = out / "uaspeech_m5.tar.bin"
    model_tar = out / "whisper_small_en.tar.bin"
    n_audio, _ = build_audio_tar(manifest, args.audio_root, audio_tar,
                                 args.expected_m5, salt)
    n_model = build_model_tar(args.model_dir, model_tar)
    bundle = write_bundle_manifest(out, audio_tar, model_tar, n_audio, n_model)
    meta = write_dataset_metadata(out, args.kaggle_user)
    (out / "anon_salt.txt").write_text(salt + "\n", encoding="utf-8")
    try:
        os.chmod(out / "anon_salt.txt", 0o600)
    except OSError:
        pass
    print(json.dumps({"n_audio_files": n_audio, "n_model_files": n_model,
                      "dataset_id": meta["id"],
                      "tar_bin": bundle["tar_bin"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
