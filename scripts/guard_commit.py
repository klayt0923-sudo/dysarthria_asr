#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Commit gate for the DSR repository — the last line of defence.

Runs before every commit (wired through ``.githooks/pre-commit``) and refuses the
commit if the index contains anything that must never reach GitHub:

===========  ===============================================================
 rule         what it blocks
===========  ===============================================================
 size         any single file larger than 2 MB (on disk)
 extension    audio, tensor, weight, archive and database formats
 path         anything inside data/ datasets/ checkpoints/ logs/ audio/ …
 secrets      .env, private keys, tokens, credential files
 identity     real UASpeech speaker ids in any committed text (must be SPK_xxx)
===========  ===============================================================

Usage
-----
    python scripts/guard_commit.py              # check the git index (pre-commit)
    python scripts/guard_commit.py --all        # check every tracked file
    python scripts/guard_commit.py --paths a b  # check specific paths

Exit code 0 = clean, 1 = violations found (commit must be aborted).
Only the Python standard library is used so the gate runs on any machine.
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import subprocess
import sys

MAX_FILE_BYTES = 2 * 1024 * 1024           # 2 MB hard limit per file
MAX_TEXT_SCAN_BYTES = 64 * 1024 * 1024     # stop scanning very large text blobs

# ---------------------------------------------------------------- extensions
FORBIDDEN_EXTENSIONS = {
    # raw audio — patient voice is sensitive medical data
    ".wav", ".flac", ".mp3", ".ogg", ".oga", ".m4a", ".aac", ".wma", ".opus",
    ".aiff", ".aif", ".sph", ".au", ".raw", ".pcm", ".wv", ".amr", ".3gp",
    # feature caches / tensors
    ".npy", ".npz", ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".pkl", ".pickle", ".joblib", ".tfrecord", ".lmdb", ".mdb",
    ".arrow", ".parquet", ".feather",
    # archives that could smuggle audio past the extension rule
    ".zip", ".tar", ".tgz", ".gz7", ".rar", ".7z", ".bz2", ".xz", ".zst",
    # databases / logs
    ".sqlite", ".sqlite3", ".log",
    # secrets
    ".pem", ".key", ".p12", ".pfx",
}

# `.gz` is allowed only for the small, whitelisted textual manifests.
GZ_ALLOWED_BASENAMES = {
    "dsr_manifest.csv.gz",
    "dsr_vocab_freq.csv.gz",
}

FORBIDDEN_PATH_COMPONENTS = {
    "data", "datasets", "dataset", "corpora", "audio", "wavs",
    "checkpoints", "ckpt", "weights", "logs", "runs", "wandb",
    "hf_cache", "torch_home", "__pycache__", "node_modules",
}

FORBIDDEN_BASENAMES = {
    ".env", "secrets.json", "credentials.json", "kaggle.json",
    "id_rsa", "id_ed25519", "id_dsa", "id_ecdsa", ".netrc",
}

TEXT_EXTENSIONS = {
    ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml",
    ".py", ".sh", ".cfg", ".ini", ".toml", ".gitignore", ".gitattributes",
    ".csv.gz",
}

# Real UASpeech speaker ids are a 1-2 letter cohort prefix (C+FM for control,
# F/M for dysarthric) followed by two digits.  They must never appear in a
# committed file; the corpus is anonymised to SPK_xxx.
#
# Underscore is deliberately NOT part of the boundary classes: real ids appear
# inside corpus filenames such as "<id>_B1_CW7_M3.wav", so treating "_" as a word
# character would silently miss every id that actually matters.
SPEAKER_ID_RE = re.compile(r"(?<![A-Za-z0-9])(?:C[FM]\d{2}|[FM]\d{2})(?![A-Za-z0-9])")

SECRET_RE = re.compile(
    r"(gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*['\"][^'\"\s]{8,}['\"])",
    re.IGNORECASE,
)

# infrastructure paths: a warning, not a hard failure
ABS_PATH_RE = re.compile(r"(/home/[A-Za-z0-9_.-]+/|/mnt/[A-Za-z0-9_.-]+/|[A-Za-z]:\\\\|[A-Za-z]:\\[A-Za-z0-9_])")

ALLOW_MARKER = "guard:allow"


class Finding:
    __slots__ = ("level", "path", "rule", "detail")

    def __init__(self, level: str, path: str, rule: str, detail: str):
        self.level = level      # "error" | "warn"
        self.path = path
        self.rule = rule
        self.detail = detail

    def __str__(self) -> str:
        tag = "ERROR" if self.level == "error" else "WARN "
        return f"  [{tag}] {self.rule:<12} {self.path}\n           {self.detail}"


# ---------------------------------------------------------------- git helpers
def _run_git(args) -> str:
    out = subprocess.run(["git"] + args, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def git_root() -> str:
    return _run_git(["rev-parse", "--show-toplevel"]).strip()


def staged_files(root: str) -> list:
    out = _run_git(["diff", "--cached", "--name-only", "--diff-filter=ACMRT"])
    return [os.path.join(root, p) for p in out.splitlines() if p.strip()]


def tracked_files(root: str) -> list:
    out = _run_git(["ls-files"])
    return [os.path.join(root, p) for p in out.splitlines() if p.strip()]


# ---------------------------------------------------------------- content scan
def _read_text(path: str):
    """Return decoded text for scannable files, else None."""
    lower = path.lower()
    try:
        if lower.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                return fh.read(MAX_TEXT_SCAN_BYTES)
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(MAX_TEXT_SCAN_BYTES)
    except Exception:
        # Corrupt archives raise zlib.error, which is not an OSError.  A content
        # scan must never crash the gate: the extension / size / path rules have
        # already run, and unreadable payloads are reported by those.
        return None


def _is_text_candidate(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(ext) for ext in TEXT_EXTENSIONS)


def scan_content(path: str) -> list:
    findings = []
    if not _is_text_candidate(path):
        return findings

    text = _read_text(path)
    if text is None:
        return findings

    if SPEAKER_ID_RE.search(text):
        ids = sorted(set(SPEAKER_ID_RE.findall(text)))[:8]
        findings.append(Finding(
            "error", path, "identity",
            f"real corpus speaker id(s) found: {ids} — the index must use SPK_001.. ids only. "
            f"Store the id mapping outside the repository."))

    secret = SECRET_RE.search(text)
    if secret:
        findings.append(Finding(
            "error", path, "secrets",
            f"credential-like string found ({secret.group(0)[:24]}…) — remove before committing."))

    if ABS_PATH_RE.search(text):
        findings.append(Finding(
            "warn", path, "abs-path",
            "contains an absolute filesystem path; prefer repo-relative paths "
            "(add a 'guard:allow' comment if intentional)."))

    return findings


# ---------------------------------------------------------------- per-file scan
def scan_file(path: str, root: str) -> list:
    findings = []
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        # Windows: the path lives on a different drive than the repository, so no
        # relative path exists.  Report the absolute path rather than crash.
        rel = str(path).replace("\\", "/")
    base = os.path.basename(path).lower()
    ext = os.path.splitext(base)[1]

    if not os.path.exists(path):
        return findings

    # 1. size
    size = os.path.getsize(path)
    if size > MAX_FILE_BYTES:
        findings.append(Finding(
            "error", rel, "size",
            f"{size / 1024 / 1024:.2f} MB exceeds the 2 MB per-file limit "
            f"({size} bytes)."))
        return findings   # do not even scan an oversize blob

    if size == 0:
        findings.append(Finding("warn", rel, "empty", "zero-byte file staged."))

    # 2. basename / directory rules
    if base in FORBIDDEN_BASENAMES:
        findings.append(Finding("error", rel, "secrets", "forbidden credential filename."))

    parts = rel.split("/")[:-1]
    bad = [p for p in parts if p.lower() in FORBIDDEN_PATH_COMPONENTS]
    if bad:
        findings.append(Finding(
            "error", rel, "path",
            f"lives under forbidden directory component(s) {bad}."))

    # 3. extension rules
    if ext in FORBIDDEN_EXTENSIONS:
        findings.append(Finding(
            "error", rel, "extension",
            f"'{ext}' files must never be committed (audio / tensor / weight / archive)."))
        return findings

    if base.endswith(".gz") and base not in GZ_ALLOWED_BASENAMES:
        findings.append(Finding(
            "error", rel, "extension",
            f"gzip file '{base}' is not on the committed-manifest allowlist "
            f"{sorted(GZ_ALLOWED_BASENAMES)}."))

    # 4. double extension traps such as evidence.wav.txt
    stem_ext = os.path.splitext(os.path.splitext(base)[0])[1]
    if stem_ext in FORBIDDEN_EXTENSIONS:
        findings.append(Finding(
            "error", rel, "extension",
            f"double extension hides a '{stem_ext}' payload."))

    # 5. content (identity / secrets / paths)
    findings.extend(scan_content(path))
    return findings


# ---------------------------------------------------------------- reporting
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DSR commit gate")
    parser.add_argument("--all", action="store_true", help="check every tracked file")
    parser.add_argument("--paths", nargs="*", default=None, help="check specific paths")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        root = git_root()
    except RuntimeError as exc:
        print(f"[guard] not a git repository: {exc}", file=sys.stderr)
        return 1

    if args.paths:
        targets = [os.path.abspath(p) for p in args.paths]
    elif args.all:
        targets = tracked_files(root)
    else:
        targets = staged_files(root)

    if not targets:
        print("[guard] nothing to check — commit gate passes (no staged files).")
        return 0

    findings = []
    for path in targets:
        try:
            findings.extend(scan_file(path, root))
        except Exception as exc:  # noqa: BLE001
            # Fail closed: an unreadable / unexpected file must block the commit,
            # never be silently skipped.
            findings.append(Finding("error", path, "scan-error",
                                    f"could not be inspected ({type(exc).__name__}: {exc}); "
                                    f"blocking the commit rather than skipping the file."))

    errors = [f for f in findings if f.level == "error"]
    warns = [f for f in findings if f.level == "warn"]

    if not args.quiet:
        print("=" * 78)
        print(f"[guard] commit gate — {len(targets)} file(s) inspected")
        print("=" * 78)
        for f in errors + warns:
            print(f)

    if errors:
        print()
        print(f"[guard] BLOCKED — {len(errors)} error(s), {len(warns)} warning(s).")
        print("[guard] The commit must not proceed. Fix the files above, or "
              "`git restore --staged <path>` to unstage them.")
        return 1

    print()
    print(f"[guard] PASS — 0 errors, {len(warns)} warning(s). "
          f"Index is privacy-clean; safe to commit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
