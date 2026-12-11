#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Commit gate for the DSR repository — v1.2.

v1.1 read every byte through ``git cat-file blob <oid>`` so it judged exactly what
enters history. v1.2 hardens the two rules that could still be talked around:

* **gzip is now fail-closed.** A ``.gz`` that cannot be decompressed, or that
  expands past 64 MB, is an *error*. v1.1 silently skipped unreadable archives
  and truncated oversize ones — both let unscanned content through the gate.
* **absolute paths cover more roots** (``/home /Users /root /data /mnt /opt
  /var /tmp`` plus Windows drive letters) and are scanned inside compressed
  payloads too.

Rules
-----
===========  =====================================================  ========
 rule         what it blocks                                        level
===========  =====================================================  ========
 size         any staged blob larger than 2 MB                      error
 extension    audio / tensor / weight / archive / db / key files    error
 extension    double extensions that hide such a payload            error
 extension    gzip files outside the committed-manifest allowlist   error
 corrupt-gzip a .gz that cannot be decompressed                     error
 gzip-too-large  a .gz expanding beyond 64 MB (never truncated)     error
 path         blobs under data/ checkpoints/ logs/ audio/ ...       error
 secrets      .env, private keys, token-shaped strings              error
 identity     real corpus speaker ids (must be SPK_xxx)             error
 abs-path     absolute host paths in committed text                 error
 scan-error   any blob that could not be inspected (fail-closed)    error
===========  =====================================================  ========

Usage
-----
    python scripts/guard_commit.py              # scan the git INDEX (pre-commit)
    python scripts/guard_commit.py --all        # scan every tracked blob
    python scripts/guard_commit.py --paths a b  # scan working-tree files (testing)

Exit code 0 = clean, 1 = violations. Standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import re
import subprocess
import sys

MAX_FILE_BYTES = 2 * 1024 * 1024
GZ_MAX_DECOMPRESSED = 64 * 1024 * 1024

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

# v1.2: the per-utterance manifest is removed. Keeping it here would have let a
# previously-tracked clinical file slip back in through the allowlist.
GZ_ALLOWED_BASENAMES = {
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

# Real UASpeech speaker ids: a 1-2 letter cohort prefix (C+FM control, F/M
# dysarthric) followed by two digits.  Underscore is deliberately NOT a boundary
# character — ids appear inside corpus filenames such as "<id>_B1_CW7_M3.wav".
SPEAKER_ID_RE = re.compile(r"(?<![A-Za-z0-9])(?:C[FM]\d{2}|[FM]\d{2})(?![A-Za-z0-9])")

SECRET_RE = re.compile(
    r"(gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*['\"][^'\"\s]{8,}['\"])",
    re.IGNORECASE,
)

# Host paths must never be published.  Each root must be followed by at least one
# path component, so a shell default such as "${TMPDIR:-...}/x" does not match,
# while a genuine absolute scratch path does.  The lookbehind keeps the match
# anchored to a token boundary: a repo-relative "src/data/build_splits.py" must
# NOT be read as the host root "/data/".  /usr and /etc are excluded on purpose —
# shebangs ("#!/usr/bin/env bash") are ubiquitous and harmless.
_ABS_ROOTS = ("home", "Users", "root", "data", "mnt", "opt", "var", "tmp")
ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-/])/(?:" + "|".join(_ABS_ROOTS) + r")/[A-Za-z0-9_.\-]+"
    r"|[A-Za-z]:[\\/][A-Za-z0-9_]"
)


class Finding:
    __slots__ = ("level", "path", "rule", "detail")

    def __init__(self, level, path, rule, detail):
        self.level = level
        self.path = path
        self.rule = rule
        self.detail = detail

    def __str__(self):
        tag = "ERROR" if self.level == "error" else "WARN "
        return f"  [{tag}] {self.rule:<15} {self.path}\n           {self.detail}"


# ---------------------------------------------------------------- git helpers
def _run_git_text(args) -> str:
    out = subprocess.run(["git"] + args, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def _run_git_bytes(args) -> bytes:
    out = subprocess.run(["git"] + args, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: "
                           f"{out.stderr.decode('utf-8', 'replace').strip()}")
    return out.stdout


def git_root() -> str:
    return _run_git_text(["rev-parse", "--show-toplevel"]).strip()


def _parse_ls_files(raw: str):
    entries = []
    for record in raw.split("\0"):
        if not record:
            continue
        meta, _, path = record.partition("\t")
        parts = meta.split()
        if len(parts) < 3:
            continue
        entries.append((path, parts[1], parts[0]))
    return entries


def index_entries(only_staged: bool = False):
    entries = _parse_ls_files(_run_git_text(["ls-files", "-s", "-z"]))
    if not only_staged:
        return entries
    staged = {p for p in _run_git_text(
        ["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMRT"]).split("\0") if p}
    return [e for e in entries if e[0] in staged]


def blob_size(oid: str) -> int:
    return int(_run_git_text(["cat-file", "-s", oid]).strip())


def blob_bytes(oid: str) -> bytes:
    return _run_git_bytes(["cat-file", "blob", oid])


# ------------------------------------------------------------- payload checks
def _is_text_candidate(name: str) -> bool:
    lower = name.lower()
    return any(lower.endswith(ext) for ext in TEXT_EXTENSIONS)


def _basename(rel: str) -> str:
    return rel.replace("\\", "/").rsplit("/", 1)[-1]


def _content_findings(rel: str, text: str):
    findings = []
    if SPEAKER_ID_RE.search(text):
        ids = sorted(set(SPEAKER_ID_RE.findall(text)))[:8]
        findings.append(Finding(
            "error", rel, "identity",
            f"real corpus speaker id(s) found: {ids} — the index must use SPK_xxx ids only."))

    secret = SECRET_RE.search(text)
    if secret:
        findings.append(Finding(
            "error", rel, "secrets",
            f"credential-like string found ({secret.group(0)[:24]}…) — remove before committing."))

    m = ABS_PATH_RE.search(text)
    if m:
        findings.append(Finding(
            "error", rel, "abs-path",
            f"absolute host path found ({m.group(0)!r}) — rewrite it as a repo-relative "
            f"path or a <PLACEHOLDER>; host paths must not be published."))
    return findings


def _gunzip_bounded(data: bytes, limit: int) -> bytes:
    """Decompress at most ``limit + 1`` bytes so a bomb cannot exhaust memory."""
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as fh:
        return fh.read(limit + 1)


def payload_findings(rel: str, data: bytes):
    """Content rules for one payload. gzip handling is fail-closed (v1.2)."""
    findings = []
    is_gz = _basename(rel).lower().endswith(".gz")

    if is_gz:
        try:
            raw = _gunzip_bounded(data, GZ_MAX_DECOMPRESSED)
        except Exception as exc:  # noqa: BLE001
            return [Finding(
                "error", rel, "corrupt-gzip",
                f"gzip payload cannot be decompressed ({type(exc).__name__}: {exc}); "
                f"the gate fails closed instead of skipping unreadable content.")]
        if len(raw) > GZ_MAX_DECOMPRESSED:
            return [Finding(
                "error", rel, "gzip-too-large",
                f"decompressed size exceeds "
                f"{GZ_MAX_DECOMPRESSED // (1024 * 1024)} MB; refusing to truncate "
                f"and accept a partially scanned archive.")]
        data = raw
    elif not _is_text_candidate(rel):
        return findings

    text = data.decode("utf-8", errors="replace")
    findings.extend(_content_findings(rel, text))
    return findings


def _meta_findings(rel: str, size: int):
    """Size / basename / directory / extension rules. Returns (findings, ext)."""
    findings = []
    name = _basename(rel)
    base = name.lower()
    ext = os.path.splitext(base)[1]

    if size > MAX_FILE_BYTES:
        findings.append(Finding(
            "error", rel, "size",
            f"{size / 1024 / 1024:.2f} MB exceeds the 2 MB per-file limit ({size} bytes)."))
        return findings, None
    if size == 0:
        findings.append(Finding("warn", rel, "empty", "zero-byte blob."))

    if base in FORBIDDEN_BASENAMES:
        findings.append(Finding("error", rel, "secrets", "forbidden credential filename."))

    parts = rel.replace("\\", "/").split("/")[:-1]
    bad = [p for p in parts if p.lower() in FORBIDDEN_PATH_COMPONENTS]
    if bad:
        findings.append(Finding("error", rel, "path",
                                f"lives under forbidden directory component(s) {bad}."))

    if ext in FORBIDDEN_EXTENSIONS:
        findings.append(Finding(
            "error", rel, "extension",
            f"'{ext}' files must never be committed (audio / tensor / weight / archive)."))
        return findings, None

    if base.endswith(".gz") and base not in GZ_ALLOWED_BASENAMES:
        findings.append(Finding(
            "error", rel, "extension",
            f"gzip file '{base}' is not on the committed-manifest allowlist "
            f"{sorted(GZ_ALLOWED_BASENAMES)}."))

    stem_ext = os.path.splitext(os.path.splitext(base)[0])[1]
    if stem_ext in FORBIDDEN_EXTENSIONS:
        findings.append(Finding("error", rel, "extension",
                                f"double extension hides a '{stem_ext}' payload."))
    return findings, ext


def scan_blob(rel: str, oid: str, mode: str = "100644"):
    size = blob_size(oid)
    findings, ext = _meta_findings(rel, size)
    if ext is None:
        return findings
    if mode == "160000":
        findings.append(Finding("warn", rel, "submodule", "gitlink; content not scanned."))
        return findings
    needs = (_basename(rel).lower().endswith(".gz")
             or _is_text_candidate(rel) or mode == "120000")
    if not needs:
        return findings
    findings.extend(payload_findings(rel, blob_bytes(oid)))
    return findings


def scan_path(path: str, root: str):
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        rel = str(path).replace("\\", "/")
    if not os.path.exists(path):
        return [Finding("error", rel, "missing", "file does not exist.")]
    findings, ext = _meta_findings(rel, os.path.getsize(path))
    if ext is None:
        return findings
    needs = _basename(rel).lower().endswith(".gz") or _is_text_candidate(rel)
    if not needs:
        return findings
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return findings + [Finding("error", rel, "scan-error", f"unreadable ({exc}).")]
    findings.extend(payload_findings(rel, data))
    return findings


# ---------------------------------------------------------------- reporting
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DSR commit gate (index blobs)")
    parser.add_argument("--all", action="store_true", help="scan every tracked blob")
    parser.add_argument("--paths", nargs="*", default=None, help="scan working-tree files")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        root = git_root()
    except RuntimeError as exc:
        print(f"[guard] not a git repository: {exc}", file=sys.stderr)
        return 1

    findings = []
    if args.paths:
        targets = [os.path.abspath(p) for p in args.paths]
        n_targets = len(targets)
        for p in targets:
            try:
                findings.extend(scan_path(p, root))
            except Exception as exc:  # noqa: BLE001
                findings.append(Finding("error", p, "scan-error",
                                        f"{type(exc).__name__}: {exc}"))
        source = "working tree (--paths)"
    else:
        entries = index_entries(only_staged=not args.all)
        n_targets = len(entries)
        source = "all tracked blobs" if args.all else "git index (staged)"
        for rel, oid, mode in entries:
            try:
                findings.extend(scan_blob(rel, oid, mode))
            except Exception as exc:  # noqa: BLE001
                findings.append(Finding("error", rel, "scan-error",
                                        f"could not inspect blob {oid[:12]} "
                                        f"({type(exc).__name__}: {exc}); blocking rather "
                                        f"than skipping."))

    if n_targets == 0:
        print("[guard] nothing to check — commit gate passes (no staged blobs).")
        return 0

    errors = [f for f in findings if f.level == "error"]
    warns = [f for f in findings if f.level == "warn"]

    if not args.quiet:
        print("=" * 78)
        print(f"[guard] commit gate v1.2 — {n_targets} blob(s) inspected from {source}")
        print("=" * 78)
        for f in errors + warns:
            print(f)

    if errors:
        print()
        print(f"[guard] BLOCKED — {len(errors)} error(s), {len(warns)} warning(s).")
        print("[guard] The commit must not proceed.")
        return 1

    print()
    print(f"[guard] PASS — 0 errors, {len(warns)} warning(s). "
          f"Index is privacy-clean; safe to commit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
