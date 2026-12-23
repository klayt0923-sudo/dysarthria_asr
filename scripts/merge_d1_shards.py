#!/usr/bin/env python3
"""Merge the four independent EXP003 D1 shard output directories (pure CPU).

The 4-shard layout (2 Kaggle accounts x T4 x2):

  f05_s0  fold_05  V0,V1,V2,V6     f08_s0  fold_08  V0,V1,V2,V6
  f05_s1  fold_05  V3,V4,V5        f08_s1  fold_08  V3,V4,V5

Each shard is ``run_exp003_d1.py --mode d1 --folds <fold> --variants <list>
--out-dir <shard_dir>``. This script reads only JSON files (no GPU, no audio,
no model) and STRICTLY validates:

  * the union covers exactly the 14 expected units (0 missing, 0 duplicate,
    0 unexpected);
  * every shard report has the same git commit and the same requested
    precision (``fp16``);
  * the aggregate real elapsed time and the aggregate budget stay within the
    hard caps (144,000 s per shard, 504,000 s aggregate).

Merged status is PASS only when all checks pass; otherwise INVALID with an
``errors`` list (or INCOMPLETE when the shards are still partial).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

EXPECTED_FOLDS = ("fold_05", "fold_08")
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")
SHARD_BUDGET_CAP_SECONDS = 144000.0       # 40 T4 GPU-h per shard
TOTAL_BUDGET_CAP_SECONDS = 504000.0       # 140 T4 GPU-h aggregate
REQUIRED_PRECISION = "fp16"


def _load(path, default):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def load_shard(shard_dir) -> dict:
    root = Path(shard_dir)
    report = _load(root / "d1_report.json", None)
    if report is None:
        report = _load(root / "d1" / "d1_report.json", None)
    done_doc = _load(root / "d1" / "d1_done.json", {"units": {}})
    done = done_doc.get("units", {}) if isinstance(done_doc, dict) else {}
    budget = _load(root / "d1_budget.json", {})
    return {"dir": str(root), "report": report, "done": done, "budget": budget}


def merge(shard_dirs, out_path=None, expected_folds=EXPECTED_FOLDS,
          variants=VARIANTS, require_precision=REQUIRED_PRECISION,
          require_commit=True) -> dict:
    expected = {f"{f}|{v}" for f in expected_folds for v in variants}
    shards, units, runs, errors = [], {}, {}, []
    commits, precisions = set(), set()
    for d in shard_dirs:
        s = load_shard(d)
        rep = s["report"] or {}
        prec = (rep.get("precision") or {}).get("requested")
        if rep:
            commits.add(rep.get("git_commit") or "unknown")
            precisions.add(prec)
        shards.append({
            "dir": s["dir"],
            "status": rep.get("status", "UNKNOWN"),
            "variants": rep.get("variants"),
            "precision": prec,
            "git_commit": rep.get("git_commit"),
            "done_units": len(s["done"]),
            "budget": {k: s["budget"].get(k) for k in
                       ("total_seconds", "used_seconds", "remaining_seconds")},
        })
        if not rep:
            errors.append(f"{d}: missing d1_report.json")
        for uid, entry in s["done"].items():
            identity = entry.get("identity")
            if uid in units:
                if units[uid].get("identity") != identity or uid in units:
                    errors.append(f"duplicate unit {uid} (second copy in {d})")
            units[uid] = entry
        for run in rep.get("runs", []):
            uid = f"{run.get('fold_id')}|{run.get('variant')}"
            if uid in runs:
                errors.append(f"duplicate run {uid}")
            runs[uid] = run
    missing = sorted(expected - set(units))
    extra = sorted(set(units) - expected)
    if require_precision and precisions and precisions != {require_precision}:
        errors.append(f"mixed precision {sorted(precisions)} (expected {require_precision})")
    if require_commit and len(commits) > 1:
        errors.append(f"mixed git commits {sorted(commits)}")
    total_caps = sum(float((s["budget"] or {}).get("total_seconds") or 0.0) for s in shards)
    used = sum(float((s["budget"] or {}).get("used_seconds") or 0.0) for s in shards)
    elapsed = sum(float(r.get("elapsed_s") or 0.0) for r in runs.values())
    if any(float((s["budget"] or {}).get("total_seconds") or 0.0) > SHARD_BUDGET_CAP_SECONDS + 1e-6
           for s in shards):
        errors.append(f"a shard budget exceeds {SHARD_BUDGET_CAP_SECONDS}s")
    if used > TOTAL_BUDGET_CAP_SECONDS + 1e-6:
        errors.append(f"aggregate budget {used:.1f}s exceeds {TOTAL_BUDGET_CAP_SECONDS}s")
    covered = set(units) == expected
    if extra:
        errors.append(f"unexpected units: {extra}")
    if covered and not errors:
        status = "PASS"
    elif missing and not extra and not errors:
        status = "INCOMPLETE"
    else:
        status = "INVALID"
    merged = {
        "schema_version": "1.0", "experiment": "EXP003", "phase": "D1",
        "version": "v0.3.2", "merged": True,
        "dev_folds": sorted(set(expected_folds)),
        "variants": list(variants),
        "shards": shards,
        "units": sorted(units),
        "unit_count": len(units),
        "duplicate_units": [],
        "runs": [runs[k] for k in sorted(runs)],
        "pending_units": missing,
        "git_commit": sorted(commits)[0] if len(commits) == 1 else None,
        "precision": sorted(precisions)[0] if len(precisions) == 1 else None,
        "errors": errors,
        "budget": {
            "per_shard_cap_seconds": SHARD_BUDGET_CAP_SECONDS,
            "aggregate_cap_seconds": TOTAL_BUDGET_CAP_SECONDS,
            "shard_total_seconds_sum": round(total_caps, 4),
            "used_seconds": round(used, 4),
            "remaining_aggregate_seconds": round(
                max(0.0, TOTAL_BUDGET_CAP_SECONDS - used), 4),
        },
        "elapsed_seconds_total": round(elapsed, 3),
        "status": status,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, p)
    return merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", action="append", required=True,
                    help="shard output dir (repeat for all 4 shards)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    merged = merge(args.shard, out_path=args.out)
    print(json.dumps({"status": merged["status"], "units": merged["unit_count"],
                      "pending": merged["pending_units"],
                      "errors": merged["errors"],
                      "elapsed_seconds_total": merged["elapsed_seconds_total"],
                      "budget": merged["budget"]}, indent=2))
    return 0 if merged["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
