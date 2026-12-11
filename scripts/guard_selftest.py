#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test for ``scripts/guard_commit.py`` (v1.1).

Two groups of cases:

**A. payload cases** (``--paths`` mode) — synthetic violations written to a
throw-away directory; checks the rule engine still fires and that a clean file is
not blocked.

**B. index cases** (default mode, in a disposable git repository) — the whole
point of v1.1: the gate must judge the **staged blob**, not the working tree.

    1. working tree clean, staged blob dirty        -> must BLOCK
    2. working tree dirty, staged blob clean        -> must ALLOW
    3. staged blob contains an absolute host path   -> must BLOCK (error)

Nothing is written inside the real repository, so a failing run can never dirty
its index.  Synthetic participant ids are assembled at runtime: writing a literal
one here would make this file itself unacceptable to the gate.

Usage
-----
    python scripts/guard_selftest.py                 # JSON report on stdout
    python scripts/guard_selftest.py --out FILE      # also write the report
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GUARD = Path(__file__).resolve().parent / "guard_commit.py"
REPO = Path(__file__).resolve().parents[1]

# All assembled at runtime so the literals never appear in this source file —
# any of them would make this file itself unacceptable to the gate.
FAKE_PARTICIPANT_ID = "F" + "0" + "3"
FAKE_HOME = "/" + "home" + "/" + "someuser" + "/models/whisper"
FAKE_UNIX_ROOT = "/" + "root" + "/" + "private_scratch"
FAKE_DRIVE = "D" + ":" + "\\" + "datasets_local"


def _write(path: Path, data, mode="wb"):
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)


# ---------------------------------------------------------------------------
# Guard invocation
# ---------------------------------------------------------------------------
def run_guard(args, cwd):
    """Run the guard with output redirected to a file (no anonymous pipes)."""
    fd, name = tempfile.mkstemp(prefix="guard_out_", suffix=".log")
    os.close(fd)
    log_path = Path(name)
    try:
        with open(log_path, "wb") as fh:
            proc = subprocess.run(
                [sys.executable, str(GUARD), *args],
                stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd),
            )
        return proc.returncode, log_path.read_text(encoding="utf-8", errors="replace")
    finally:
        log_path.unlink(missing_ok=True)


def _git(args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          text=True)


# ---------------------------------------------------------------------------
# Group A — payload cases via --paths
# ---------------------------------------------------------------------------
def build_payload_cases(tmp: Path):
    cases = [("payload", "oversize 3MB text", None, tmp / "oversize_notes.txt",
              "block", "size")]
    _write(tmp / "oversize_notes.txt", "x" * (3 * 1024 * 1024))

    for label, ext in (("raw audio", ".wav"), ("tensor cache", ".npy"),
                       ("model weight", ".pt"), ("log file", ".log"),
                       ("private key", ".pem")):
        p = tmp / f"synthetic{ext}"
        _write(p, b"RIFF" + bytes(range(64)))
        cases.append(("payload", label, None, p, "block", "extension"))

    cred = tmp / ".env"
    _write(cred, "API_TOKEN=abcdefghijk\n")
    cases.append(("payload", "dotenv credential file", None, cred, "block", "secrets"))

    leaky = tmp / "manifest_with_identity.csv"
    _write(leaky, f"spk,utt\n{FAKE_PARTICIPANT_ID}_B1_CW1,1\n")
    cases.append(("payload", "real participant id in a manifest", None, leaky,
                  "block", "identity"))

    secret = tmp / "tokens.md"
    _write(secret, "github token ghp_" + "A" * 24 + "\n")
    cases.append(("payload", "credential-looking string", None, secret, "block", "secrets"))

    double = tmp / "evidence.wav.txt"
    _write(double, "not really audio\n")
    cases.append(("payload", "double-extension payload", None, double, "block", "extension"))

    badgz = tmp / "random_archive.csv.gz"
    _write(badgz, b"\x1f\x8b\x08\x00" + b"\x00" * 32)
    cases.append(("payload", "gzip not on the manifest allowlist", None, badgz,
                  "block", "extension"))

    abspath = tmp / "notes_with_host_path.md"
    _write(abspath, f"weights were loaded from {FAKE_HOME}\n")
    cases.append(("payload", "absolute host path in text", None, abspath,
                  "block", "abs-path"))

    unix_root = tmp / "notes_with_unix_root.md"
    _write(unix_root, f"scratch dir was {FAKE_UNIX_ROOT}\n")
    cases.append(("payload", "extended root path in text", None, unix_root,
                  "block", "abs-path"))

    drive = tmp / "notes_with_drive_path.md"
    _write(drive, f"local copy at {FAKE_DRIVE}\n")
    cases.append(("payload", "windows drive path in text", None, drive,
                  "block", "abs-path"))

    # gzip fail-closed (v1.2). Both use an allowlisted basename so the
    # gzip-not-allowlisted rule does not mask the rule under test.
    corrupt_dir = tmp / "corrupt_gz"
    corrupt_dir.mkdir()
    corrupt = corrupt_dir / "dsr_vocab_freq.csv.gz"
    _write(corrupt, b"this is definitely not a gzip stream")
    cases.append(("payload", "corrupt gzip -> BLOCK (fail-closed)", None, corrupt,
                  "block", "corrupt-gzip"))

    bomb_dir = tmp / "bomb_gz"
    bomb_dir.mkdir()
    bomb = bomb_dir / "dsr_vocab_freq.csv.gz"
    _write(bomb, gzip.compress(b"\0" * (65 * 1024 * 1024)))
    cases.append(("payload", "gzip expanding past 64 MB -> BLOCK", None, bomb,
                  "block", "gzip-too-large"))

    clean = tmp / "clean_note.md"
    _write(clean, "# a perfectly ordinary research note\n\n- no audio\n- no identity\n")
    cases.append(("payload", "clean markdown", None, clean, "allow", None))

    return cases


# ---------------------------------------------------------------------------
# Group B — index cases in a disposable repository
# ---------------------------------------------------------------------------
def make_repo(tmp: Path) -> Path:
    repo = tmp / "throwaway_repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(["init", "-q"], repo)
    _git(["config", "user.email", "selftest@example.invalid"], repo)
    _git(["config", "user.name", "guard selftest"], repo)
    return repo


def build_index_cases(tmp: Path):
    """Return [(name, repo_dir, expected, expected_rule)]."""
    cases = []

    # 1. working tree clean, staged blob dirty -> BLOCK
    repo = make_repo(tmp / "idx_dirty_staged")
    f = repo / "identity_manifest.csv"
    _write(f, f"spk,utt\n{FAKE_PARTICIPANT_ID}_B1_CW1,1\n")
    _git(["add", "identity_manifest.csv"], repo)
    _write(f, "spk,utt\nSPK_001_B1_CW1,1\n")       # working tree now clean
    cases.append(("index", "staged dirty / worktree clean -> BLOCK", repo, "block", "identity"))

    # 2. working tree dirty, staged blob clean -> ALLOW
    repo = make_repo(tmp / "idx_clean_staged")
    f = repo / "identity_manifest.csv"
    _write(f, "spk,utt\nSPK_001_B1_CW1,1\n")
    _git(["add", "identity_manifest.csv"], repo)
    _write(f, f"spk,utt\n{FAKE_PARTICIPANT_ID}_B1_CW1,1\n")   # worktree dirty
    cases.append(("index", "staged clean / worktree dirty -> ALLOW", repo, "allow", None))

    # 3. staged blob carries an absolute host path -> BLOCK (error, not warning)
    repo = make_repo(tmp / "idx_abs_path")
    f = repo / "notes.md"
    _write(f, f"# notes\n\nmodel dir: {FAKE_HOME}\n")
    _git(["add", "notes.md"], repo)
    cases.append(("index", "staged absolute host path -> BLOCK", repo, "block", "abs-path"))

    # 4. staged clean blob -> ALLOW (false-positive guard)
    repo = make_repo(tmp / "idx_clean_allowed")
    f = repo / "notes.md"
    _write(f, "# notes\n\nmodel dir: $DSR_MODEL_DIR\n")
    _git(["add", "notes.md"], repo)
    cases.append(("index", "staged clean file -> ALLOW", repo, "allow", None))

    return cases


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="guard_selftest_"))
    results = []
    try:
        for group, label, ctx, path, expected, rule in build_payload_cases(tmp):
            code, text = run_guard(["--paths", str(path)], cwd=REPO)
            got_block = code != 0
            ok = (got_block if expected == "block" else not got_block)
            if ok and expected == "block" and rule:
                ok = rule in text
            results.append({
                "group": group, "case": label, "expected": expected,
                "expected_rule": rule, "exit_code": code,
                "outcome": "blocked" if got_block else "allowed",
                "passed": bool(ok),
                "guard_says": [ln.strip() for ln in text.splitlines()
                               if ln.strip().startswith("[ERROR]")][:2],
            })

        for group, label, repo, expected, rule in build_index_cases(tmp):
            code, text = run_guard([], cwd=repo)
            got_block = code != 0
            ok = (got_block if expected == "block" else not got_block)
            if ok and expected == "block" and rule:
                ok = rule in text
            results.append({
                "group": group, "case": label, "expected": expected,
                "expected_rule": rule, "exit_code": code,
                "outcome": "blocked" if got_block else "allowed",
                "passed": bool(ok),
                "guard_says": [ln.strip() for ln in text.splitlines()
                               if ln.strip().startswith("[ERROR]")][:2],
            })
    finally:
        if args.keep:
            print(f"[selftest] kept temp dir: {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "suite": "guard_commit_selftest",
        "guard_version": "v1.1 (index-blob based)",
        "n_cases": len(results),
        "n_passed": sum(1 for r in results if r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "n_payload_cases": sum(1 for r in results if r["group"] == "payload"),
        "n_index_cases": sum(1 for r in results if r["group"] == "index"),
        "cases": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
