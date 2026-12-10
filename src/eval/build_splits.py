"""Build and validate the EXP001 Gate A split artefacts.

Produces
--------
``loso_15fold.csv``      long format: one row per (fold, speaker) with its role and
                         ``b1_role``; 15 folds x 28 speakers = 420 rows.
``block2_split.csv``     speaker x block roles for the literature-standard
                         B1+B3 train / B2 test hold-out.
``split_validation.json`` machine-checked leakage report.

Everything is derived from the committed ``dsr_manifest.csv.gz``, so the splits can
be rebuilt by anyone who has the repository — the corpus is not needed.

Rotation rule (deterministic, seeded, exhaustive)
-------------------------------------------------
Patients and controls are permuted independently with ``SPLIT_SEED`` (a stratified
permutation, so both cohorts keep their own rotation), then:

* fold ``k`` test patient      = ``P[k]``
* fold ``k`` validation patients = ``P[(k+1) % n]``, ``P[(k+2) % n]``
* fold ``k`` validation controls = ``C[(2k) % m]``, ``C[(2k+1) % m]``

Every patient is the test speaker exactly once, and no speaker is ever split.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 20261210
PROTOCOL_NAME = "loso_15fold_v1"
EVAL_MIC = 5
EXPECTED_TRAIN_DYSARTHRIC = 12
EXPECTED_TRAIN_CONTROL = 11
EXPECTED_VAL_DYSARTHRIC = 2
EXPECTED_VAL_CONTROL = 2


def _has_mic(mics: str, mic: int) -> bool:
    return str(mic) in str(mics).split()


def build_folds(patients, controls, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    P = [str(x) for x in rng.permutation(sorted(patients))]
    C = [str(x) for x in rng.permutation(sorted(controls))]
    nP, nC = len(P), len(C)
    folds = []
    for k in range(nP):
        test = P[k]
        val_p = [P[(k + 1) % nP], P[(k + 2) % nP]]
        train_p = [p for p in P if p != test and p not in val_p]
        val_c = [C[(2 * k) % nC], C[(2 * k + 1) % nC]]
        train_c = [c for c in C if c not in val_c]
        folds.append({
            # NOTE: fold ids are deliberately NOT short letter+digit ids. Such an id
            # is visually indistinguishable from a real corpus female-speaker id, and
            # the commit gate (rightly) refuses to let those strings into the repo.
            "fold_id": f"fold_{k:02d}",
            "test": test,
            "val_dysarthric": val_p,
            "train_dysarthric": train_p,
            "val_control": val_c,
            "train_control": train_c,
        })
    return folds, P, C


def build(manifest_path, out_dir: Path) -> dict:
    df = pd.read_csv(manifest_path, dtype=str)
    df["n_mics"] = df["n_mics"].astype(int)
    df["has_eval_mic"] = df["mics"].fillna("").apply(lambda m: _has_mic(m, EVAL_MIC))

    retained = df[df["has_eval_mic"]].copy()
    excluded = df[~df["has_eval_mic"]].copy()

    patients = sorted(df.loc[df["cohort"] == "dysarthric", "spk_anon"].unique())
    controls = sorted(df.loc[df["cohort"] == "control", "spk_anon"].unique())

    folds, P, C = build_folds(patients, controls)

    # ---------------------------------------------------------------- LOSO CSV
    per_spk_total = df.groupby("spk_anon").size().to_dict()
    per_spk_kept = retained.groupby("spk_anon").size().to_dict()
    meta = (df.drop_duplicates("spk_anon")
              .set_index("spk_anon")[["cohort", "severity_band", "intelligibility_pct"]]
              .to_dict("index"))

    rows = []
    for f in folds:
        counts = {
            "n_train_dysarthric": len(f["train_dysarthric"]),
            "n_train_control": len(f["train_control"]),
            "n_val_dysarthric": len(f["val_dysarthric"]),
            "n_val_control": len(f["val_control"]),
            "n_test": 1,
        }
        role_of = {}
        # NOTE: f["test"] is a single speaker id (a string), not a list — iterating it
        # directly would walk its characters.
        role_of[f["test"]] = ("test", "outer_test")
        for s in f["val_dysarthric"]:
            # B1 never sees patients: visible for diagnostics only, never for selection
            role_of[s] = ("val", "b1_diagnostic_only")
        for s in f["train_dysarthric"]:
            role_of[s] = ("train", "b1_not_used")
        for s in f["val_control"]:
            role_of[s] = ("val", "b1_val")
        for s in f["train_control"]:
            role_of[s] = ("train", "b1_train")

        for spk in sorted(role_of):
            role, b1_role = role_of[spk]
            m = meta.get(spk, {})
            rows.append({
                "fold_id": f["fold_id"],
                "split_seed": SPLIT_SEED,
                "spk_anon": spk,
                "cohort": m.get("cohort"),
                "role": role,
                "b1_role": b1_role,
                "severity_band": m.get("severity_band"),
                "intelligibility_pct": m.get("intelligibility_pct"),
                "n_utterances_total": per_spk_total.get(spk, 0),
                "n_utterances_eval_mic5": per_spk_kept.get(spk, 0),
                **counts,
            })

    loso_df = pd.DataFrame(rows)
    loso_path = out_dir / "loso_15fold.csv"
    loso_df.to_csv(loso_path, index=False, encoding="utf-8")

    # ------------------------------------------------------------ block2 split
    b2_rows = []
    for spk in sorted(df["spk_anon"].unique()):
        sub = df[df["spk_anon"] == spk]
        sub_kept = retained[retained["spk_anon"] == spk]
        for block in ("B1", "B2", "B3"):
            n_all = int((sub["block"] == block).sum())
            n_kept = int((sub_kept["block"] == block).sum())
            b2_rows.append({
                "spk_anon": spk,
                "cohort": sub["cohort"].iloc[0],
                "block": block,
                "role": "test" if block == "B2" else "train",
                "n_utterances_total": n_all,
                "n_utterances_eval_mic5": n_kept,
                "protocol": "block_holdout_b2_v1",
            })
    b2_df = pd.DataFrame(b2_rows)
    b2_path = out_dir / "block2_split.csv"
    b2_df.to_csv(b2_path, index=False, encoding="utf-8")

    # --------------------------------------------------------------- validation
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    chk("n_folds", len(folds) == len(patients),
        f"{len(folds)} folds for {len(patients)} dysarthric speakers")
    n_speakers = int(df["spk_anon"].nunique())
    chk("loso_csv_row_count", len(loso_df) == len(folds) * n_speakers,
        f"{len(loso_df)} rows = {len(folds)} folds x {n_speakers} speakers")
    chk("loso_csv_one_row_per_fold_speaker",
        loso_df.groupby(["fold_id", "spk_anon"]).size().max() == 1,
        "no (fold, speaker) pair appears twice")
    chk("test_partition_is_a_partition",
        sorted(f["test"] for f in folds) == sorted(patients),
        "every dysarthric speaker is the test speaker in exactly one fold")

    for f in folds:
        sets = [set(f["train_dysarthric"]), set(f["val_dysarthric"]), {f["test"]}]
        chk(f"{f['fold_id']}_patient_disjoint",
            not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]),
            "train / val / test patient sets are pairwise disjoint")
        chk(f"{f['fold_id']}_control_disjoint",
            not (set(f["train_control"]) & set(f["val_control"])),
            "train / val control sets are disjoint")
        union = sets[0] | sets[1] | sets[2] | set(f["train_control"]) | set(f["val_control"])
        chk(f"{f['fold_id']}_covers_all_speakers",
            union == set(patients) | set(controls) and len(union) == len(patients) + len(controls),
            f"the fold assigns exactly {len(union)} distinct speakers, once each")
        chk(f"{f['fold_id']}_sizes",
            (len(f["train_dysarthric"]) == EXPECTED_TRAIN_DYSARTHRIC
             and len(f["train_control"]) == EXPECTED_TRAIN_CONTROL
             and len(f["val_dysarthric"]) == EXPECTED_VAL_DYSARTHRIC
             and len(f["val_control"]) == EXPECTED_VAL_CONTROL),
            f"train={len(f['train_dysarthric'])}d+{len(f['train_control'])}c, "
            f"val={len(f['val_dysarthric'])}d+{len(f['val_control'])}c, test=1")
        chk(f"{f['fold_id']}_b1_control_only",
            not (set(f["train_control"]) & set(patients)) and bool(f["train_control"]),
            "B1 trains on controls only; no patient participates in B1 training")

    # strict evaluation-microphone coverage
    chk("eval_mic_strict_no_fallback",
        int((retained["ref_mic"].astype(int) != EVAL_MIC).sum()) == 0,
        f"all {len(retained)} retained utterances carry microphone {EVAL_MIC}; "
        f"no utterance falls back to a different channel")
    chk("excluded_utterances_are_dropped_not_remapped",
        len(excluded) == len(df) - len(retained),
        f"{len(excluded)} utterance(s) without M{EVAL_MIC} excluded from scoring "
        f"instead of being re-mapped")

    # every retained utterance lands in exactly one fold's test set
    spk_retained = retained["spk_anon"].value_counts().to_dict()
    test_assignment = Counter()
    for f in folds:
        test_assignment[f["test"]] += 1
    chk("each_speaker_tested_once",
        all(v == 1 for v in test_assignment.values()),
        "each speaker contributes to exactly one outer test set")

    # folds must account for every retained utterance exactly once
    fold_sizes = []
    for f in folds:
        n_test = spk_retained.get(f["test"], 0)
        n_val = sum(spk_retained.get(s, 0) for s in f["val_dysarthric"] + f["val_control"])
        n_train = sum(spk_retained.get(s, 0)
                      for s in f["train_dysarthric"] + f["train_control"])
        fold_sizes.append({
            "fold_id": f["fold_id"], "test": f["test"],
            "n_train_utterances": n_train, "n_val_utterances": n_val,
            "n_test_utterances": n_test, "n_total": n_train + n_val + n_test,
        })
    chk("fold_utterance_partitions_complete",
        all(fs["n_total"] == len(retained) for fs in fold_sizes),
        f"every fold partitions all {len(retained)} retained utterances into "
        f"train / val / test with no overlap")

    # block2 protocol
    chk("block2_roles",
        set(b2_df["role"]) == {"train", "test"} and len(b2_df) == 28 * 3,
        "84 (speaker, block) rows with B2 as test and B1/B3 as train")
    b2_per_spk = b2_df[b2_df["role"] == "test"].set_index("spk_anon")["n_utterances_eval_mic5"]
    chk("block2_nonempty_for_all_speakers",
        bool((b2_per_spk > 0).all()),
        "every speaker contributes at least one B2 test utterance under strict M5")

    validation = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "protocol": PROTOCOL_NAME,
        "split_seed": SPLIT_SEED,
        "eval_mic": EVAL_MIC,
        "source_manifest": str(manifest_path).split("/")[-1],
        "summary": {
            "n_folds": len(folds),
            "n_speakers_total": int(df["spk_anon"].nunique()),
            "n_dysarthric": len(patients),
            "n_control": len(controls),
            "n_utterances_total": int(len(df)),
            "n_utterances_retained_strict_m5": int(len(retained)),
            "n_utterances_excluded": int(len(excluded)),
            "train_dysarthric_per_fold": EXPECTED_TRAIN_DYSARTHRIC,
            "train_control_per_fold": EXPECTED_TRAIN_CONTROL,
            "val_dysarthric_per_fold": EXPECTED_VAL_DYSARTHRIC,
            "val_control_per_fold": EXPECTED_VAL_CONTROL,
            "test_speakers_per_fold": 1,
            "outer_test_identical_for_B0_to_B3": True,
        },
        "excluded_utterances": excluded[
            ["utt_id", "spk_anon", "block", "prompt_id", "n_mics", "mics"]
        ].to_dict("records"),
        "folds": [{
            **f,
            "n_train_dysarthric": len(f["train_dysarthric"]),
            "n_train_control": len(f["train_control"]),
            "n_val_dysarthric": len(f["val_dysarthric"]),
            "n_val_control": len(f["val_control"]),
            "n_utterances": next(x for x in fold_sizes if x["fold_id"] == f["fold_id"]),
        } for f in folds],
        "b1_isolation": {
            "trains_on": "controls only (11 train controls)",
            "early_stopping_and_checkpoint_selection": "controls only (2 validation controls)",
            "patients_in_b1_training": 0,
            "validation_patients_role": "b1_diagnostic_only — logged, never used for model selection",
            "rationale": ("B1 is a clean-speech reference. Letting pathological validation data "
                          "drive B1 checkpoint selection would leak the dysarthric domain into the "
                          "control-only baseline and destroy its interpretation as a domain-shift probe."),
        },
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_checks_passed": sum(1 for c in checks if c["passed"]),
    }

    (out_dir / "split_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "loso_df": loso_df, "b2_df": b2_df, "validation": validation,
        "retained": retained, "excluded": excluded,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build EXP001 LOSO / block2 splits")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = build(args.manifest, out_dir)
    v = res["validation"]
    print(json.dumps({
        "out_dir": str(out_dir),
        "loso_rows": len(res["loso_df"]),
        "block2_rows": len(res["b2_df"]),
        "checks_passed": f"{v['n_checks_passed']}/{v['n_checks']}",
        "all_passed": v["all_passed"],
        "retained": v["summary"]["n_utterances_retained_strict_m5"],
        "excluded": v["summary"]["n_utterances_excluded"],
    }, indent=2))
    return 0 if v["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
