"""EXP003 v2.0 P0-3 — per-fold whitelist bundle packager (pure CPU, no audio).

Each fold bundle contains ONLY the whitelisted train/val utterance metadata
(fields: utt_id, spk_anon, block, prompt_id, role, severity_band, cohort).
Hard fail-closed assertions:
  * exact per-role counts (fold_05/fold_08: 11,695 train / 2,040 val);
  * 0 test rows, 0 Block-2 reserved rows, 0 salt, 0 real identity mapping,
    0 full manifest (rows are a strict subset with whitelisted fields only).
No audio is copied or uploaded by this script.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE_SCHEMA = "exp003_v2_whitelist_bundle_v1"
ALLOWED_FIELDS = ("utt_id", "spk_anon", "block", "prompt_id", "role",
                  "severity_band", "cohort")
EXPECTED_COUNTS = {"fold_05": {"train": 11695, "val": 2040},
                   "fold_08": {"train": 11695, "val": 2040}}
FORBIDDEN_KEYS = {"salt", "anon_salt", "identity", "spk_real", "speaker_dir",
                  "real_id", "speaker", "name"}
REAL_ID_RE = re.compile(r"(?<![A-Za-z0-9_])(?:C[FM]\d{2}|[FM]\d{2})(?![A-Za-z0-9_])")


class PackError(RuntimeError):
    pass


def load_manifest(path) -> dict:
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = r["utt_id"]
            if key in rows:
                raise PackError(f"duplicate utt_id in manifest: {key}")
            rows[key] = r
    if not rows:
        raise PackError("manifest is empty")
    return rows


def load_fold_roles(path):
    roles = defaultdict(dict)
    severity = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]
            if r.get("severity_band"):
                severity[r["fold_id"]][r["spk_anon"]] = r["severity_band"]
    return dict(roles), dict(severity)


def load_reserved(paths):
    reserved = set()
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise PackError(f"Block-2 reserved list missing: {p}")
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                role = r.get("role", r.get("split", ""))
                if role == "test":
                    reserved.add((r["spk_anon"], r["block"]))
    if not reserved:
        raise PackError("Block-2 reserved list is empty")
    return reserved


def _is_m5(row) -> bool:
    return "5" in (row.get("mics") or "").split()


def build_bundle(manifest: dict, roles: dict, reserved: set, fold: str,
                 expected: dict | None = None) -> dict:
    exp = dict(expected or EXPECTED_COUNTS.get(fold, {}))
    fold_roles = roles.get(fold) or {}
    rows = []
    counts = {"train": 0, "val": 0}
    excluded = {"test": 0, "block2_reserved": 0, "missing_role": 0}
    for uid in sorted(manifest):
        r = manifest[uid]
        if not _is_m5(r):
            continue
        spk = r["spk_anon"]
        role = fold_roles.get(spk)
        if role is None:
            excluded["missing_role"] += 1
            continue
        if role == "test":
            excluded["test"] += 1
            continue
        if (spk, r["block"]) in reserved:
            excluded["block2_reserved"] += 1
            continue
        if role not in ("train", "val"):
            excluded["missing_role"] += 1
            continue
        rows.append({"utt_id": uid, "spk_anon": spk, "block": r["block"],
                     "prompt_id": r["prompt_id"], "role": role,
                     "severity_band": r.get("severity_band", ""),
                     "cohort": r.get("cohort", "")})
        counts[role] += 1
    bundle = {
        "schema_version": BUNDLE_SCHEMA, "fold": fold,
        "note": "whitelist subset only; no audio, no salt, no identity map, no full manifest",
        "counts": {"train": counts["train"], "val": counts["val"],
                   "test": 0, "block2_reserved": 0},
        "excluded_counts": excluded,
        "expected_counts": exp,
        "rows": rows,
    }
    validate_bundle(bundle, reserved=reserved, expected=exp)
    return bundle


def validate_bundle(bundle: dict, reserved: set | None = None,
                    expected: dict | None = None) -> dict:
    """Fail-closed validator (also used for negative isolation tests)."""
    if not isinstance(bundle, dict) or bundle.get("schema_version") != BUNDLE_SCHEMA:
        raise PackError("bad bundle schema")
    fold = bundle.get("fold")
    if fold not in EXPECTED_COUNTS:
        raise PackError(f"unexpected fold {fold!r}")
    exp = dict(expected) if expected is not None else dict(EXPECTED_COUNTS[fold])
    rows = bundle.get("rows")
    if not isinstance(rows, list) or not rows:
        raise PackError("bundle rows missing/empty")
    if bundle.get("counts", {}).get("test", 0) != 0 or bundle.get("counts", {}).get("block2_reserved", 0) != 0:
        raise PackError("counts claim test/block2 rows present")
    counts = {"train": 0, "val": 0}
    for i, r in enumerate(rows):
        if set(r.keys()) != set(ALLOWED_FIELDS):
            raise PackError(f"row {i} has non-whitelisted fields: {sorted(set(r) ^ set(ALLOWED_FIELDS))}")
        if r.get("role") == "test" or r.get("role") not in ("train", "val"):
            raise PackError(f"row {i} forbidden role {r.get('role')!r}")
        if reserved is not None and (r.get("spk_anon"), r.get("block")) in reserved:
            raise PackError(f"row {i} is a Block-2 reserved recording")
        if r.get("block") == "B2":
            raise PackError(f"row {i} has block B2 (Block-2 reserved block)")
        if not re.match(r"^SPK_\d{3}$", str(r.get("spk_anon", ""))):
            raise PackError(f"row {i} speaker is not anonymous SPK_xxx")
        counts[r["role"]] += 1
    if counts["train"] != exp["train"] or counts["val"] != exp["val"]:
        raise PackError(f"{fold}: counts {counts} != expected {exp}")
    if bundle.get("counts", {}).get("train") != counts["train"] or \
            bundle.get("counts", {}).get("val") != counts["val"]:
        raise PackError("declared counts do not match rows")
    # forbidden keys / real identity in serialized bundle
    text = json.dumps(bundle, ensure_ascii=False)
    for k in FORBIDDEN_KEYS:
        if f'"{k}"' in text:
            raise PackError(f"forbidden key {k!r} present in bundle")
    m = REAL_ID_RE.search(text)
    if m:
        raise PackError(f"real speaker id pattern present: {m.group(0)}")
    return {"fold": fold, "train": counts["train"], "val": counts["val"],
            "n_rows": len(rows), "test": 0, "block2_reserved": 0}


def package(out_dir, manifest_path, folds_path, reserved_paths, folds=None,
            expected=None) -> dict:
    manifest = load_manifest(manifest_path)
    roles, _ = load_fold_roles(folds_path)
    reserved = load_reserved(reserved_paths)
    folds = list(folds or EXPECTED_COUNTS.keys())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"schema_version": BUNDLE_SCHEMA, "folds": {}, "reserved_pairs": len(reserved)}
    for fold in folds:
        exp = (expected or {}).get(fold, EXPECTED_COUNTS[fold])
        bundle = build_bundle(manifest, roles, reserved, fold, exp)
        p = out / f"{fold}_whitelist.json"
        p.write_text(json.dumps(bundle, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        summary["folds"][fold] = {
            "file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "counts": bundle["counts"], "excluded": bundle["excluded_counts"]}
    (out / "whitelist_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"))
    ap.add_argument("--folds", default=str(REPO / "experiments/exp_001_baseline/loso_15fold.csv"))
    ap.add_argument("--reserved", action="append", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds-select", nargs="+", default=["fold_05", "fold_08"])
    args = ap.parse_args(argv)
    reserved = args.reserved or [
        str(REPO / "experiments/exp_001_baseline/block2_split.csv"),
        str(REPO / "experiments/exp_001_baseline/block2_ctest_pbdsr2024.csv")]
    res = package(args.out_dir, args.manifest, args.folds, reserved,
                  folds=args.folds_select)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
