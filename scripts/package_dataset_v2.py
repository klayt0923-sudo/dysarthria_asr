"""EXP003 v2.0.1 P0-3 / R3 — per-fold whitelist bundle packager (pure CPU, no audio).

Each fold bundle contains ONLY the whitelisted train/val utterance metadata
(fields: utt_id, spk_anon, block, prompt_id, role, severity_band, cohort).
Fail-closed assertions (R3 hardened):
  * fold-role table rejects duplicate (fold_id, spk_anon) records;
  * bundle rows must have unique utt_id, block in {"B1","B3"}, and match the
    authoritative fold-role table AND the authoritative raw manifest field by
    field (spk_anon/block/prompt_id/role/severity_band/cohort, M5 recording);
  * 0 test / 0 Block-2 / 0 salt / 0 real identity / 0 full manifest;
  * exact per-role counts (fold_05/fold_08: 11,695 train / 2,040 val);
  * formal loader re-verifies the bundle file SHA256 before any audio is opened.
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
ALLOWED_BLOCKS = ("B1", "B3")
EXPECTED_COUNTS = {"fold_05": {"train": 11695, "val": 2040},
                   "fold_08": {"train": 11695, "val": 2040}}
FORBIDDEN_KEYS = {"salt", "anon_salt", "identity", "spk_real", "speaker_dir",
                  "real_id", "speaker", "name"}
REAL_ID_RE = re.compile(r"(?<![A-Za-z0-9_])(?:C[FM]\d{2}|[FM]\d{2})(?![A-Za-z0-9_])")


class PackError(RuntimeError):
    pass


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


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
    """R3: duplicate (fold_id, spk_anon) records are a hard PackError."""
    roles = defaultdict(dict)
    severity = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            fold = r["fold_id"]
            spk = r["spk_anon"]
            if spk in roles[fold]:
                raise PackError(
                    f"duplicate fold-role record for ({fold}, {spk}): "
                    f"{roles[fold][spk]!r} vs {r['role']!r}")
            if r["role"] not in ("train", "val", "test"):
                raise PackError(f"invalid role {r['role']!r} for ({fold}, {spk})")
            roles[fold][spk] = r["role"]
            if r.get("severity_band"):
                severity[fold][spk] = r["severity_band"]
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
    validate_bundle(bundle, reserved=reserved, expected=exp,
                    fold_roles=roles, manifest=manifest)
    return bundle


def validate_bundle(bundle: dict, reserved: set | None = None,
                    expected: dict | None = None,
                    fold_roles: dict | None = None,
                    manifest: dict | None = None) -> dict:
    """Fail-closed validator (also used for negative isolation tests).

    R3: authoritative fold_roles + raw manifest are REQUIRED; every row is
    cross-checked and utt_id uniqueness is enforced.
    """
    if fold_roles is None or manifest is None:
        raise PackError("authoritative fold_roles and manifest are required (R3)")
    if not isinstance(bundle, dict) or bundle.get("schema_version") != BUNDLE_SCHEMA:
        raise PackError("bad bundle schema")
    fold = bundle.get("fold")
    if fold not in EXPECTED_COUNTS:
        raise PackError(f"unexpected fold {fold!r}")
    exp = dict(expected) if expected is not None else dict(EXPECTED_COUNTS[fold])
    rows = bundle.get("rows")
    if not isinstance(rows, list) or not rows:
        raise PackError("bundle rows missing/empty")
    if bundle.get("counts", {}).get("test", 0) != 0 or \
            bundle.get("counts", {}).get("block2_reserved", 0) != 0:
        raise PackError("counts claim test/block2 rows present")
    fold_role_map = fold_roles.get(fold) or {}
    counts = {"train": 0, "val": 0}
    seen = set()
    for i, r in enumerate(rows):
        if set(r.keys()) != set(ALLOWED_FIELDS):
            raise PackError(f"row {i} has non-whitelisted fields: {sorted(set(r) ^ set(ALLOWED_FIELDS))}")
        uid = r.get("utt_id")
        if not isinstance(uid, str) or not uid:
            raise PackError(f"row {i} missing utt_id")
        if uid in seen:
            raise PackError(f"row {i} duplicate utt_id {uid!r}")
        seen.add(uid)
        if r.get("role") == "test" or r.get("role") not in ("train", "val"):
            raise PackError(f"row {i} forbidden role {r.get('role')!r}")
        if r.get("block") not in ALLOWED_BLOCKS:
            raise PackError(f"row {i} forbidden block {r.get('block')!r}")
        if reserved is not None and (r.get("spk_anon"), r.get("block")) in reserved:
            raise PackError(f"row {i} is a Block-2 reserved recording")
        if not re.match(r"^SPK_\d{3}$", str(r.get("spk_anon", ""))):
            raise PackError(f"row {i} speaker is not anonymous SPK_xxx")
        # authoritative fold-role cross-check (R3)
        auth_role = fold_role_map.get(r["spk_anon"])
        if auth_role is None:
            raise PackError(f"row {i} speaker {r['spk_anon']} absent from fold-role table")
        if auth_role == "test":
            raise PackError(f"row {i} speaker {r['spk_anon']} is a test speaker")
        if auth_role != r["role"]:
            raise PackError(
                f"row {i} role {r['role']!r} != authoritative role {auth_role!r} "
                f"for {r['spk_anon']}")
        # authoritative raw manifest cross-check (R3)
        src = manifest.get(uid)
        if src is None:
            raise PackError(f"row {i} utt_id {uid!r} absent from raw manifest")
        if not _is_m5(src):
            raise PackError(f"row {i} utt_id {uid!r} is not an M5 recording")
        for fld in ("spk_anon", "block", "prompt_id"):
            if str(r.get(fld)) != str(src.get(fld)):
                raise PackError(
                    f"row {i} field {fld}={r.get(fld)!r} != manifest {src.get(fld)!r}")
        for fld in ("severity_band", "cohort"):
            if fld in src and str(src.get(fld, "")) != str(r.get(fld, "")):
                raise PackError(
                    f"row {i} field {fld}={r.get(fld)!r} != manifest {src.get(fld)!r}")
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


def verify_bundle_file(path, sha256_expected: str, fold_roles: dict,
                       manifest: dict, reserved: set | None = None,
                       expected: dict | None = None) -> dict:
    """Formal loader: verify file SHA256 BEFORE any audio is opened, then validate."""
    p = Path(path)
    if not p.exists():
        raise PackError(f"whitelist bundle missing: {p}")
    digest = _sha256_file(p)
    if not sha256_expected or digest != str(sha256_expected):
        raise PackError(f"whitelist bundle sha256 mismatch: {digest} != {sha256_expected}")
    bundle = json.loads(p.read_text(encoding="utf-8"))
    validate_bundle(bundle, reserved=reserved, expected=expected,
                    fold_roles=fold_roles, manifest=manifest)
    bundle["_bundle_sha256"] = digest
    return bundle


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
            "file": str(p), "sha256": _sha256_file(p),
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
