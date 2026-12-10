#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test for ``scripts/guard_commit.py``.

Creates a throw-away directory of synthetic violations, runs the real guard
against each file with ``--paths``, and asserts that the guard blocks exactly the
files it should — and passes the one clean file.

Nothing is written inside the repository, so a failing run can never dirty the
index.  The synthetic participant id is assembled at runtime on purpose: writing
a literal one here would make this very file unacceptable to the gate.

Usage
-----
    python scripts/guard_selftest.py            # prints a JSON report, exit 0/1
    python scripts/guard_selftest.py --keep     # keep the temp dir for inspection
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GUARD = Path(__file__).resolve().parent / "guard_commit.py"
REPO = Path(__file__).resolve().parents[1]

# Assembled at runtime so that the literal never appears in this source file.
FAKE_PARTICIPANT_ID = "F" + "0" + "3"


def _write(path: Path, data, mode="wb"):
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)


def build_cases(tmp: Path):
    """Return [(name, path, expected_outcome, expected_rule)]."""
    cases = []
    big = tmp / "oversize_notes.txt"
    _write(big, "x" * (3 * 1024 * 1024))          # 3 MB > 2 MB limit
    cases.append(("oversize 3MB text", big, "block", "size"))

    for name, ext in (("raw audio", ".wav"), ("tensor cache", ".npy"),
                      ("model weight", ".pt"), ("log file", ".log"),
                      ("private key", ".pem")):
        p = tmp / f"synthetic{ext}"
        _write(p, b"RIFF" + bytes(range(64)))
        cases.append((name, p, "block", "extension"))

    cred = tmp / ".env"
    _write(cred, "API_TOKEN=abcdefghijk\n")
    cases.append(("dotenv credential file", cred, "block", "secrets"))

    leaky = tmp / "manifest_with_identity.csv"
    _write(leaky, f"spk,utt\n{FAKE_PARTICIPANT_ID}_B1_CW1,1\n")
    cases.append(("real participant id in a manifest", leaky, "block", "identity"))

    secret = tmp / "tokens.md"
    _write(secret, "github token ghp_" + "A" * 24 + "\n")
    cases.append(("credential-looking string", secret, "block", "secrets"))

    double = tmp / "evidence.wav.txt"
    _write(double, "not really audio\n")
    # the guard inspects the *stem* extension and must see the hidden .wav
    cases.append(("double-extension payload", double, "block", "extension"))

    badgz = tmp / "random_archive.csv.gz"
    _write(badgz, b"\x1f\x8b\x08\x00" + b"\x00" * 32)
    cases.append(("gzip not on the manifest allowlist", badgz, "block", "extension"))

    clean = tmp / "clean_note.md"
    _write(clean, "# a perfectly ordinary research note\n\n- no audio\n- no identity\n")
    cases.append(("clean markdown", clean, "allow", None))

    return cases


def run_guard(paths):
    """Run the guard with stdout/stderr redirected to a file.

    Redirecting to a real file instead of ``capture_output=True`` keeps this
    working in environments where creating anonymous pipes for a child process is
    denied; the exit code and the log text are all the test needs.
    """
    fd, name = tempfile.mkstemp(prefix="guard_out_", suffix=".log")
    os.close(fd)                     # Windows cannot delete the file while the fd is open
    log_path = Path(name)
    try:
        with open(log_path, "wb") as fh:
            proc = subprocess.run(
                [sys.executable, str(GUARD), "--paths", *[str(p) for p in paths]],
                stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO),
            )
        text = log_path.read_text(encoding="utf-8", errors="replace")
        return proc.returncode, text
    finally:
        log_path.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default=None, help="write the JSON report to this path")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="guard_selftest_"))
    results = []
    try:
        for name, path, expected, rule in build_cases(tmp):
            code, text = run_guard([path])
            got_block = code != 0
            ok = (got_block if expected == "block" else not got_block)
            if ok and expected == "block" and rule:
                ok = rule in text
            highlighted = [ln.strip() for ln in text.splitlines()
                           if ln.strip().startswith("[ERROR]")]
            results.append({
                "case": name,
                "expected": expected,
                "expected_rule": rule,
                "exit_code": code,
                "outcome": "blocked" if got_block else "allowed",
                "passed": bool(ok),
                "guard_says": highlighted[:2],
            })

        # a whole-directory run must also fail
        all_files = [p for _n, p, _e, _r in build_cases(tmp)]
        code_all, _ = run_guard(all_files)
        results.append({
            "case": "mixed batch (all files at once)",
            "expected": "block", "expected_rule": None,
            "exit_code": code_all,
            "outcome": "blocked" if code_all != 0 else "allowed",
            "passed": code_all != 0,
            "guard_says": [],
        })
    finally:
        if args.keep:
            print(f"[selftest] kept temp dir: {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "suite": "guard_commit_selftest",
        "n_cases": len(results),
        "n_passed": sum(1 for r in results if r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "cases": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
