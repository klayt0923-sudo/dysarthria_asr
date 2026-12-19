"""EXP003 v0.1 — leak-free dev acoustic profile (train split only, CPU, no model).

For the *training* speakers of one LOSO fold (default `fold_00`), compute four
utterance-level descriptors and aggregate them by severity band:

    duration_s            utterance length in seconds
    hi_lo_mel_db          10*log10(mean mel energy above 4 kHz / below 4 kHz)
    spectral_tilt_db_khz  slope of the mean log-power spectrum vs frequency (dB/kHz)
    silence_ratio         fraction of 25 ms frames more than 20 dB below the 95th
                          percentile frame energy

No speaker-level rows are written: only per-band aggregates with their speaker
count ``n``. The validation and outer-test speakers of the fold are excluded and
asserted absent, so EXP003's development view never touches an evaluation split.

The profile is descriptive evidence for Module A's design space. It does NOT
assert that any adapter should suppress noise.

Usage::

    python -m src.audits.exp003_acoustic_profile \
        --manifest experiments/exp_000_data_audit/dsr_manifest.csv.gz \
        --folds experiments/exp_001_baseline/loso_15fold.csv \
        --fold fold_00 \
        --audio-root <DSR_DATA_ROOT>/audio/noisereduce \
        --audio-root <DSR_WORK_DIR>/uasspeech_control_extracted/UASpeech/audio/noisereduce \
        --out experiments/exp_003_innovation/dev_acoustic_profile.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import build_speaker_map, load_salt, parse_filename

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
FMIN, FMAX = 0.0, 8000.0
BANDS = ["control", "mild", "moderate", "severe", "profound", "unrated"]


def mel_filterbank():
    """Whisper's 80-bin Mel filterbank (slaney, 0-8 kHz) -> (n_mels, n_freq).

    v0.2: use the same filterbank the Whisper front end uses, so the 4 kHz
    split can be taken from the real filter centre frequencies instead of
    assuming the 40th mel bin sits at 4 kHz.
    """
    from transformers.audio_utils import mel_filter_bank

    fb = mel_filter_bank(num_frequency_bins=N_FFT // 2 + 1, num_mel_filters=N_MELS,
                         min_frequency=FMIN, max_frequency=FMAX, sampling_rate=SR,
                         norm="slaney", mel_scale="slaney")
    return np.asarray(fb, dtype=np.float32).T       # (n_mels, n_freq)


def mel_centres_hz(fb):
    """Weighted centre frequency of each mel filter, in Hz."""
    freqs = np.linspace(0.0, SR / 2.0, N_FFT // 2 + 1)
    w = np.clip(fb.astype(np.float64), 0.0, None)
    return (w * freqs[None, :]).sum(axis=1) / np.clip(w.sum(axis=1), 1e-9, None)


def split_at_4khz(fb, boundary_hz=4000.0):
    """Index of the first mel filter whose centre is at or above ``boundary_hz``."""
    centres = mel_centres_hz(fb)
    first_high = int(np.sum(centres < boundary_hz))
    first_high = max(1, min(N_MELS - 1, first_high))
    return first_high, centres


def _frame_mel(x, fb):
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    window = np.hanning(N_FFT).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    return spec.astype(np.float32) @ fb.T          # (T, N_MELS)


def features_from_audio(path, fb, first_high_bin):
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        raise ValueError(f"{path}: sample rate {sr} != {SR}")
    dur = len(x) / SR
    mel = _frame_mel(x, fb)                          # (T, 80)
    # hi/lo split at the first Whisper mel filter whose centre is >= 4 kHz
    lo = mel[:, :first_high_bin].sum(axis=1).mean() + 1e-12
    hi = mel[:, first_high_bin:].sum(axis=1).mean() + 1e-12
    hi_lo_db = 10.0 * math.log10(hi / lo)
    # spectral tilt: log power vs frequency, 80 Hz .. 7.8 kHz, per kHz
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    sel = (freqs >= 80.0) & (freqs <= 7800.0)
    logp = np.log(spec_mean_power(x) + 1e-12)
    slope = np.polyfit(freqs[sel] / 1000.0, logp[sel], 1)[0]   # natural-log power / kHz
    tilt_db_khz = slope * (10.0 / math.log(10.0))
    # silence: frame energy > 20 dB below the 95th percentile is silent
    e = (mel.sum(axis=1))
    p95 = np.percentile(e, 95) if len(e) else 1.0
    silence_ratio = float((e < 0.01 * max(p95, 1e-12)).mean()) if len(e) else 0.0
    return {"duration_s": float(dur), "hi_lo_mel_db": float(hi_lo_db),
            "spectral_tilt_db_khz": float(tilt_db_khz),
            "silence_ratio": float(silence_ratio)}


def spec_mean_power(x):
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    window = np.hanning(N_FFT).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    return spec.mean(axis=0)


def _worker(args):
    path, fb, first_high_bin = args
    return features_from_audio(path, fb, first_high_bin)


def load_manifest(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return {r["utt_id"]: r for r in csv.DictReader(fh)}


def load_fold_roles(path):
    roles = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]
    return dict(roles)


def build_index(roots):
    files = []
    for root in roots:
        p = Path(root)
        if not p.is_dir():
            raise FileNotFoundError(f"audio root missing: {root}")
        files.extend(p.iterdir())
    speakers = {d.name.upper() for d in files if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = {}
    for root in roots:
        for spkdir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for wav in sorted(spkdir.glob("*_M5.wav")):
                try:
                    rec = parse_filename(wav.name)
                except Exception:  # noqa: BLE001
                    continue
                spk = anon.get(rec["spk"])
                if spk:
                    index[(spk, rec["block"], rec["prompt_id"])] = wav
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP003 leak-free dev acoustic profile")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", default="fold_00")
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    roles = load_fold_roles(args.folds)[args.fold]
    train_spk = {s for s, r in roles.items() if r == "train"}
    excluded = {s for s, r in roles.items() if r != "train"}
    if train_spk & excluded:
        raise SystemExit("leakage guard: a speaker is both train and non-train")
    index = build_index(args.audio_root)
    fb = mel_filterbank()
    first_high_bin, centres = split_at_4khz(fb)
    hi_lo_split = {
        "boundary_hz": 4000.0,
        "n_low_bins": first_high_bin,
        "n_high_bins": N_MELS - first_high_bin,
        "first_high_bin_index": first_high_bin,
        "last_low_bin_index": first_high_bin - 1,
        "centre_hz_last_low_bin": round(float(centres[first_high_bin - 1]), 2),
        "centre_hz_first_high_bin": round(float(centres[first_high_bin]), 2),
    }

    # bucket utterances by the severity band of their *train* speaker
    utts_by_band, spk_by_band = defaultdict(list), defaultdict(set)
    for u, r in manifest.items():
        if r["spk_anon"] not in train_spk:
            continue
        if "5" not in (r.get("mics") or "").split():
            continue
        key = (r["spk_anon"], r["block"], r["prompt_id"])
        p = index.get(key)
        if p is None:
            continue
        band = r.get("severity_band") if r.get("cohort") == "dysarthric" else "control"
        band = band if band in BANDS else "unrated"
        utts_by_band[band].append((u, str(p)))
        spk_by_band[band].add(r["spk_anon"])

    jobs = [(str(p), fb, first_high_bin) for band in BANDS
            for _u, p in utts_by_band.get(band, [])]
    if not jobs:
        raise SystemExit("no train-split utterances resolved")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        feats = list(ex.map(_worker, jobs, chunksize=64))

    out = {"schema_version": "1.0", "experiment": "EXP003",
           "artifact": "dev_acoustic_profile", "status": "dev_only",
           "fold_used": args.fold, "roles_used": ["train"],
           "leakage_guard": {"train_speakers": len(train_spk),
                             "non_train_speakers_excluded": len(excluded),
                             "val_or_test_speaker_used": False},
           "feature_definitions": {
               "duration_s": "utterance length in seconds",
               "hi_lo_mel_db": (f"10*log10(mean mel energy of bins "
                                f"{first_high_bin}-79 / bins 0-{first_high_bin - 1}); "
                                f"split at the first Whisper mel filter centre >= 4 kHz"),
               "spectral_tilt_db_khz": "slope of log power spectrum vs frequency, "
                                       "80 Hz..7.8 kHz, in dB per kHz",
               "silence_ratio": "fraction of 25 ms frames more than 20 dB below the "
                                "95th-percentile frame energy",
           },
           "hi_lo_split": hi_lo_split,
           "note": "descriptive only; it does NOT license Module A to assume noise "
                   "suppression, and it never touches validation/test speakers",
           "buckets": {}}
    i = 0
    for band in BANDS:
        n_u = len(utts_by_band.get(band, []))
        if n_u == 0:
            continue
        items = feats[i:i + n_u]
        i += n_u
        agg = {}
        for k in ("duration_s", "hi_lo_mel_db", "spectral_tilt_db_khz", "silence_ratio"):
            vals = [f[k] for f in items]
            agg[k] = {"mean": round(statistics.fmean(vals), 6),
                      "sd": round(statistics.pstdev(vals), 6),
                      "median": round(statistics.median(vals), 6)}
        out["buckets"][band] = {
            "n_speakers": len(spk_by_band[band]),
            "n_utterances": n_u,
            "features": agg,
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({b: {"n_speakers": v["n_speakers"], "n_utterances": v["n_utterances"]}
                      for b, v in out["buckets"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
