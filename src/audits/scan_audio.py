"""Day-0 pure-CPU acoustic scan of a UASpeech-style corpus.

For every ``*.wav`` under the given roots this records:

* byte size and exact SHA256 (leakage / duplicate detection),
* container truth: sample rate, channels, bit depth (subtype), frame count,
* duration, absolute peak, DC offset, RMS level in dBFS,
* clipping ratio  — fraction of samples with |x| >= CLIP_THRESHOLD,
* frame-energy statistics -> noise floor (p10) / speech level (p90),
  estimated SNR = p90 - p10 and silence ratio (frames > SILENCE_DROP dB
  below the speech level).

Everything is computed with libsndfile + numpy.  No GPU, no torch, no write to
the dataset.  Designed to run as ``python -m src.audits.scan_audio``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import AUDIO_SUBDIR, parse_filename

CLIP_THRESHOLD = 0.999          # |x| >= this counts as a clipped sample (PCM16 full scale)
FRAME_MS = 25.0                 # analysis frame for energy statistics
HOP_MS = 10.0
SILENCE_DROP_DB = 30.0          # frames this far below speech level count as silence
MIN_DURATION_S = 0.2            # below this an utterance is flagged "too_short"
EPS = 1e-12


# ---------------------------------------------------------------------------
# Per-file analysis
# ---------------------------------------------------------------------------
def analyse_file(path: str) -> dict:
    import soundfile as sf  # imported per-process

    rec: dict = {"path": path, "err": None}
    try:
        parsed = parse_filename(path)
    except Exception as exc:  # noqa: BLE001
        rec["err"] = f"FilenameParseError: {exc}"
        return rec
    rec.update(parsed)

    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        rec["err"] = f"IOError: {exc}"
        return rec

    rec["bytes"] = len(raw)
    if len(raw) == 0:
        rec["err"] = "EmptyFile"
        rec["sha256"] = ""
        return rec

    import hashlib

    rec["sha256"] = hashlib.sha256(raw).hexdigest()

    try:
        with sf.SoundFile(io.BytesIO(raw)) as fh:
            sr = int(fh.samplerate)
            ch = int(fh.channels)
            subtype = str(fh.subtype)
            frames = int(fh.frames)
            data = fh.read(dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001
        rec["err"] = f"DecodeError: {type(exc).__name__}: {exc}"
        return rec

    rec["sr"] = sr
    rec["channels"] = ch
    rec["subtype"] = subtype
    rec["frames"] = frames
    rec["duration_s"] = frames / sr if sr else None

    x = data.mean(axis=1) if ch > 1 else data[:, 0]
    n = x.shape[0]
    if n == 0:
        rec["err"] = "ZeroFrames"
        return rec

    absx = np.abs(x)
    peak = float(absx.max())
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    rec["peak"] = peak
    rec["peak_dbfs"] = 20.0 * np.log10(peak + EPS)
    rec["rms_dbfs"] = 20.0 * np.log10(rms + EPS)
    rec["dc_offset"] = float(np.mean(x))
    rec["clip_ratio"] = float(np.count_nonzero(absx >= CLIP_THRESHOLD) / n)

    win = max(1, int(FRAME_MS / 1000.0 * sr))
    hop = max(1, int(HOP_MS / 1000.0 * sr))
    if n >= win:
        n_frames = 1 + (n - win) // hop
        idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
        frames_x = x[idx].astype(np.float64)
        energy_db = 10.0 * np.log10(np.mean(frames_x ** 2, axis=1) + EPS)
        p10, p90 = np.percentile(energy_db, [10.0, 90.0])
        rec["energy_p10_dbfs"] = float(p10)
        rec["energy_p90_dbfs"] = float(p90)
        rec["snr_est_db"] = float(p90 - p10)
        rec["silence_ratio"] = float(np.count_nonzero(energy_db < (p90 - SILENCE_DROP_DB)) / n_frames)
        rec["n_frames"] = int(n_frames)
    else:
        rec["energy_p10_dbfs"] = None
        rec["energy_p90_dbfs"] = None
        rec["snr_est_db"] = None
        rec["silence_ratio"] = None
        rec["n_frames"] = 0

    rec["too_short"] = bool(rec["duration_s"] is not None and rec["duration_s"] < MIN_DURATION_S)
    rec["silent"] = bool(rms <= 1e-6)
    return rec


# ---------------------------------------------------------------------------
# Parallel driver
# ---------------------------------------------------------------------------
def _worker(path: str) -> dict:
    return analyse_file(path)


SKIP_BASENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def is_macos_resource_fork(name: str) -> bool:
    """macOS AppleDouble sidecars (``._foo.wav``) are metadata, not audio."""
    return name.startswith("._")


def discover_wavs(roots, stats: dict | None = None) -> list:
    found = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            print(f"[scan] WARNING missing root: {root}", file=sys.stderr)
            continue
        if root.is_file() and root.suffix.lower() == ".wav":
            found.append(str(root))
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if not fn.lower().endswith(".wav"):
                    continue
                if is_macos_resource_fork(fn) or fn in SKIP_BASENAMES:
                    if stats is not None:
                        stats["n_skipped_sidecar"] = stats.get("n_skipped_sidecar", 0) + 1
                    continue
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def run_scan(roots, out_path, procs: int | None = None, limit: int | None = None) -> dict:
    import multiprocessing as mp

    discover_stats: dict = {}
    paths = discover_wavs(roots, stats=discover_stats)
    if limit:
        paths = paths[:limit]
    procs = procs or min(24, max(1, (os.cpu_count() or 4) - 2))
    print(f"[scan] {len(paths)} wav files | procs={procs}", file=sys.stderr, flush=True)

    t0 = time.time()
    n_ok = n_err = 0
    n_done = 0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout, \
            mp.Pool(processes=procs) as pool:
        for rec in pool.imap_unordered(_worker, paths, chunksize=64):
            n_done += 1
            if rec.get("err"):
                n_err += 1
            else:
                n_ok += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n_done % 5000 == 0:
                rate = n_done / max(time.time() - t0, 1e-6)
                print(f"[scan] {n_done}/{len(paths)}  {rate:.0f} files/s", file=sys.stderr, flush=True)

    elapsed = time.time() - t0
    summary = {
        "roots": [str(r) for r in roots],
        "n_files": len(paths),
        "n_ok": n_ok,
        "n_err": n_err,
        "n_skipped_sidecar": discover_stats.get("n_skipped_sidecar", 0),
        "elapsed_s": round(elapsed, 2),
        "files_per_s": round(len(paths) / elapsed, 1) if elapsed else None,
        "out": str(out_path),
    }
    print(json.dumps(summary, indent=2), file=sys.stderr)
    # sidecar consumed by src.audits.run_all
    try:
        Path(str(out_path) + ".summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
    except OSError:
        pass
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pure-CPU UASpeech acoustic scan")
    ap.add_argument("--root", action="append", required=True,
                    help="dataset root (or a single .wav); repeatable")
    ap.add_argument("--include-audio-subdir", action="store_true", default=True,
                    help="(default) treat --root as the dataset root containing audio/noisereduce")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: stop after N files")
    args = ap.parse_args(argv)

    roots = []
    for r in args.root:
        p = Path(r)
        if p.is_dir() and (p / AUDIO_SUBDIR).is_dir():
            roots.append(p / AUDIO_SUBDIR)
        else:
            roots.append(p)

    run_scan(roots, args.out, procs=args.procs, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
