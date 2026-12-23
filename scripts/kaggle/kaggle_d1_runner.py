#!/usr/bin/env python3
"""Kaggle kernel runner for EXP003 D1 (T4 x2 per account, fp16, 2 shards each).

The full D1 run is split into 4 shards (2 Kaggle accounts x T4 x2):

  acct1 kernel (run with --fold fold_05):
      GPU 0  f05_s0  --folds fold_05 --variants V0,V1,V2,V6
      GPU 1  f05_s1  --folds fold_05 --variants V3,V4,V5
  acct2 kernel (run with --fold fold_08):
      GPU 0  f08_s0  --folds fold_08 --variants V0,V1,V2,V6
      GPU 1  f08_s1  --folds fold_08 --variants V3,V4,V5

Steps (pure Python; no secrets, no host paths hard-coded):

  1. Locate ``bundle_manifest.json`` + the two ``.tar.bin`` files under
     ``--input-root`` (default ``/kaggle/input``), verify SHA256 and extract to
     ``--tmp-root`` (default ``/kaggle/tmp``):
       uaspeech_m5.tar.bin      -> <tmp-root>/audio
       whisper_small_en.tar.bin -> <tmp-root>/whisper-small.en
     Extraction is idempotent (marker records the manifest sha256). If an
     ``anon_salt.txt`` is present it is passed via DSR_ANON_SALT_FILE.
  2. Optional resume: copy a previous private checkpoint dataset (shard dirs
     ``f05_s0``/``f05_s1``/``f08_s0``/``f08_s1`` with d1/checkpoints,
     d1_done.json, d1_budget.json, d1_report.json) into ``--work-root``.
  3. Launch the account's two shards in parallel on CUDA_VISIBLE_DEVICES=0/1
     with ``--precision fp16 --max-session-seconds 39600 --budget-seconds 144000``
     and separate --out-dir per shard.
  4. Aggregate the exit codes and, when all shards here exit 0, run
     ``scripts/merge_d1_shards.py`` over the shard dirs present in --work-root
     (the final 4-shard merge can be re-run anywhere with all four dirs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHARD_SPECS = {
    "fold_05": (("f05_s0", "0", "V0,V1,V2,V6"), ("f05_s1", "1", "V3,V4,V5")),
    "fold_08": (("f08_s0", "0", "V0,V1,V2,V6"), ("f08_s1", "1", "V3,V4,V5")),
}
ALL_SHARD_DIRS = ("f05_s0", "f05_s1", "f08_s0", "f08_s1")
SHARD_BUDGET_SECONDS = 144000.0


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _find(names, root):
    """Find a named file under root; differing copies are an error."""
    hits = []
    for name in names:
        hits.extend(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"none of {names} found under {root}")
    first = hits[0]
    for other in hits[1:]:
        if other.stat().st_size != first.stat().st_size or \
                sha256_file(str(other)) != sha256_file(str(first)):
            raise RuntimeError(f"conflicting copies of {other.name}: {first} vs {other}")
    return first


def verify_and_extract(input_root, tmp_root, expected=("uaspeech_m5.tar.bin",
                                                       "whisper_small_en.tar.bin")):
    manifest_path = _find(["bundle_manifest.json"], input_root)
    bundle = json.loads(manifest_path.read_text(encoding="utf-8"))
    tar_record = bundle.get("tar_bin", {})
    tmp_root = Path(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    marker_path = tmp_root / "extract_marker.json"
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    for name in expected:
        src = _find([name], input_root)
        record = tar_record.get(name)
        if record is None or "sha256" not in record:
            raise RuntimeError(f"bundle_manifest.json has no sha256 for {name}")
        digest = sha256_file(str(src))
        if digest != record["sha256"]:
            raise RuntimeError(f"{name}: sha256 {digest} != manifest {record['sha256']}")
        print(f"[input] {name}: sha256 OK", flush=True)
        if marker.get(name) == digest:
            print(f"[input] {name}: already extracted (same sha256)", flush=True)
            continue
        with tarfile.open(str(src), "r") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(path=str(tmp_root), filter="data")
            else:  # pragma: no cover - old python
                tf.extractall(path=str(tmp_root))
        marker[name] = digest
        marker_path.write_text(json.dumps(marker, indent=2), encoding="utf-8")
        print(f"[input] {name}: extracted to {tmp_root}", flush=True)
    salt = None
    for cand in Path(input_root).rglob("anon_salt.txt"):
        salt = cand
        break
    return {
        "audio_root": tmp_root / "audio",
        "model_dir": tmp_root / "whisper-small.en",
        "salt_file": salt,
        "bundle": bundle,
    }


def copy_checkpoint_input(checkpoint_input, work_root, shard_dirs=ALL_SHARD_DIRS):
    src = Path(checkpoint_input)
    if not src.is_dir():
        print(f"[resume] checkpoint input not found: {src}", flush=True)
        return []
    copied = []
    work = Path(work_root)
    for name in shard_dirs:
        for cand in src.rglob(name):
            if cand.is_dir():
                shutil.copytree(cand, work / name, dirs_exist_ok=True)
                copied.append(str(work / name))
                print(f"[resume] restored {cand} -> {work / name}", flush=True)
                break
    return copied


def build_shard_command(fold, gpu, *, shard_name=None, out_dir, model_dir,
                        audio_root, variants, precision="fp16",
                        max_session_seconds=39600.0,
                        fold_budget_seconds=SHARD_BUDGET_SECONDS,
                        python=None):
    py = python or sys.executable
    out_dir = Path(out_dir)
    return [py, "-m", "src.train.run_exp003_d1", "--mode", "d1",
            "--folds", fold, "--variants", variants, "--precision", precision,
            "--max-session-seconds", str(max_session_seconds),
            "--budget-seconds", str(fold_budget_seconds),
            "--model-dir", str(model_dir),
            "--audio-root", str(audio_root),
            "--out-dir", str(out_dir),
            "--out", str(out_dir / "d1_report.json")], {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--tmp-root", default="/kaggle/tmp")
    ap.add_argument("--work-root", default="/kaggle/working")
    ap.add_argument("--repo-dir", default=str(REPO))
    ap.add_argument("--fold", choices=list(SHARD_SPECS), default="fold_05",
                    help="this account's fold: fold_05 (acct1) or fold_08 (acct2)")
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--max-session-seconds", type=float, default=39600.0)
    ap.add_argument("--fold-budget-seconds", type=float,
                    default=SHARD_BUDGET_SECONDS)
    ap.add_argument("--checkpoint-input", default=None,
                    help="optional private checkpoint dataset dir to resume from")
    args = ap.parse_args(argv)

    repo = Path(args.repo_dir)
    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)

    info = verify_and_extract(args.input_root, args.tmp_root)
    if args.checkpoint_input:
        copy_checkpoint_input(args.checkpoint_input, work)
    else:
        for name in ALL_SHARD_DIRS:
            for cand in Path(args.input_root).rglob(name):
                if cand.is_dir():
                    copy_checkpoint_input(cand.parent, work)
                    break
            else:
                continue
            break

    specs = SHARD_SPECS[args.fold]
    procs = []
    for shard_name, gpu, variants in specs:
        out_dir = work / shard_name
        cmd, extra_env = build_shard_command(
            args.fold, gpu, shard_name=shard_name, out_dir=out_dir,
            model_dir=info["model_dir"], audio_root=info["audio_root"],
            variants=variants, precision=args.precision,
            max_session_seconds=args.max_session_seconds,
            fold_budget_seconds=args.fold_budget_seconds,
            python=sys.executable)
        env = os.environ.copy()
        env.update(extra_env)
        if info.get("salt_file"):
            env["DSR_ANON_SALT_FILE"] = str(info["salt_file"])
        log = open(work / f"{shard_name}.log", "w", encoding="utf-8")
        print(f"[launch] {shard_name} on CUDA_VISIBLE_DEVICES={gpu}: {' '.join(cmd)}",
              flush=True)
        procs.append((shard_name, subprocess.Popen(cmd, cwd=str(repo), env=env,
                                                   stdout=log, stderr=subprocess.STDOUT), log))
    codes = {}
    for shard_name, proc, log in procs:
        codes[shard_name] = proc.wait()
        log.flush()
        log.close()
        print(f"[exit] {shard_name}: {codes[shard_name]}", flush=True)
    ok = all(c == 0 for c in codes.values())
    shard_dirs = [str(work / n) for n in ALL_SHARD_DIRS if (work / n).is_dir()]
    if ok and shard_dirs:
        merged = work / "d1_merged_report.json"
        merge_cmd = [sys.executable, str(repo / "scripts" / "merge_d1_shards.py")]
        for d in shard_dirs:
            merge_cmd += ["--shard", d]
        merge_cmd += ["--out", str(merged)]
        rc = subprocess.call(merge_cmd, cwd=str(repo))
        print(f"[merge] exit={rc} -> {merged} (shards present: "
              f"{[Path(d).name for d in shard_dirs]})", flush=True)
        ok = ok and rc == 0
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
