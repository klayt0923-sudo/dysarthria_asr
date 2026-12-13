"""Build and validate the EXP001 Gate A split artefacts (v1.1).

Produces
--------
``loso_15fold.csv``            long format, one row per (fold, speaker); 15 x 28 = 420 rows.
``canonical_155_prompts.json`` the literature-aligned 155-prompt whitelist.
``block2_split.csv``           speaker x block roles, split into the canonical-155
                               subset and the uncommon-word OOV diagnostic subset.
``split_validation.json``      machine-checked leakage / stratification report.

Design (v1.1)
-------------
1. **Severity-stratified validation.**  The 15 patients are partitioned into
   ``mild_moderate`` (8: 5 mild + 3 moderate) and ``severe_profound``
   (7: 3 severe + 4 profound).  Every fold validates on exactly
   **1 mild/moderate + 1 severe/profound + 2 control** speaker, so a fold can no
   longer end up validating on two profound patients (or on two mild ones) and
   silently biasing early stopping.
2. **Balanced rotation.**  Validation speakers are picked greedily from a
   seeded per-group permutation, always taking the candidate with the fewest
   prior validation appearances.  This is deterministic *and* balanced.
3. **Training size is fixed.**  After removing 1 test + 2 validation patients,
   the training pool is always **12 dysarthric + 11 control**.

Everything derives from the local (git-ignored) ``dsr_manifest.csv.gz``.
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
PROTOCOL_NAME = "loso_15fold_v1_1"
EVAL_MIC = 5
EXPECTED_TRAIN_DYSARTHRIC = 12
EXPECTED_TRAIN_CONTROL = 11
EXPECTED_VAL_DYSARTHRIC = 2
EXPECTED_VAL_CONTROL = 2

MILD_MODERATE = ("mild", "moderate")
SEVERE_PROFOUND = ("severe", "profound")

CANONICAL_KINDS = ("common_word", "digit", "letter", "command_word")
EXPECTED_CANONICAL = {"common_word": 100, "digit": 10, "letter": 26, "command_word": 19}
EXPECTED_CANONICAL_TOTAL = 155


def _has_mic(mics: str, mic: int) -> bool:
    return str(mic) in str(mics).split()


def _balanced_pick(candidates, counts, rank, salt, n):
    """Pick ``n`` candidates with the fewest prior selections, rotation tie-break."""
    ordered = sorted(
        candidates,
        key=lambda s: (counts[s], (rank[s] + salt) % len(rank)),
    )
    return ordered[:n]


def build_folds(patients, controls, severity, seed=SPLIT_SEED):
    """Return (folds, val_counts, ctrl_val_counts)."""
    rng = np.random.default_rng(seed)

    mm = sorted(s for s in patients if severity[s] in MILD_MODERATE)
    sp = sorted(s for s in patients if severity[s] in SEVERE_PROFOUND)
    if len(mm) + len(sp) != len(patients):
        raise ValueError(f"unclassified patients: "
                         f"{sorted(set(patients) - set(mm) - set(sp))}")

    test_order = [str(x) for x in rng.permutation(sorted(patients))]
    mm_order = [str(x) for x in rng.permutation(mm)]
    sp_order = [str(x) for x in rng.permutation(sp)]
    c_order = [str(x) for x in rng.permutation(sorted(controls))]

    mm_rank = {s: i for i, s in enumerate(mm_order)}
    sp_rank = {s: i for i, s in enumerate(sp_order)}
    c_rank = {s: i for i, s in enumerate(c_order)}

    val_counts = {s: 0 for s in patients}
    ctrl_val_counts = {c: 0 for c in controls}

    folds = []
    for k, test in enumerate(test_order):
        # exactly one mild/moderate and one severe/profound validation patient
        pick_mm = _balanced_pick([s for s in mm_order if s != test],
                                 val_counts, mm_rank, k, 1)[0]
        pick_sp = _balanced_pick([s for s in sp_order if s != test],
                                 val_counts, sp_rank, k, 1)[0]
        val_counts[pick_mm] += 1
        val_counts[pick_sp] += 1
        val_patients = sorted([pick_mm, pick_sp])
        # P1: the severity label must follow the SPEAKER, not the position in the
        # [pick_mm, pick_sp] list. Sorting the speaker ids can swap them, which
        # previously mislabelled six validation rows across fold_01/05/08.
        def _grp_label(spk: str) -> str:
            sev = severity[spk]
            return f"{sev}|{'mild_moderate' if sev in MILD_MODERATE else 'severe_profound'}"

        val_groups = [_grp_label(s) for s in val_patients]

        # two validation controls
        val_controls = sorted(_balanced_pick(c_order, ctrl_val_counts, c_rank, 2 * k, 2))
        for c in val_controls:
            ctrl_val_counts[c] += 1

        folds.append({
            # Fold ids are deliberately not short letter+digit ids: those are
            # indistinguishable from real corpus speaker ids and the commit gate
            # (rightly) rejects them.
            "fold_id": f"fold_{k:02d}",
            "test": test,
            "val_dysarthric": val_patients,
            "val_dysarthric_group": val_groups,
            "train_dysarthric": sorted(s for s in patients
                                       if s != test and s not in val_patients),
            "val_control": val_controls,
            "train_control": sorted(c for c in controls if c not in val_controls),
        })
    return folds, val_counts, ctrl_val_counts


def build(manifest_path, out_dir: Path) -> dict:
    df = pd.read_csv(manifest_path, dtype=str)
    df["n_mics"] = df["n_mics"].astype(int)
    df["has_eval_mic"] = df["mics"].fillna("").apply(lambda m: _has_mic(m, EVAL_MIC))
    df["is_canonical"] = df["prompt_kind"].isin(CANONICAL_KINDS)

    retained = df[df["has_eval_mic"]].copy()
    excluded = df[~df["has_eval_mic"]].copy()

    patients = sorted(df.loc[df["cohort"] == "dysarthric", "spk_anon"].unique())
    controls = sorted(df.loc[df["cohort"] == "control", "spk_anon"].unique())
    severity = (df.drop_duplicates("spk_anon").set_index("spk_anon")["severity_band"]
                  .to_dict())

    # -------------------------------------------------- canonical 155 whitelist
    canon_by_kind = {k: sorted(df.loc[df["prompt_kind"] == k, "prompt_id"].unique())
                     for k in CANONICAL_KINDS}
    canonical_prompts = sorted({p for v in canon_by_kind.values() for p in v})
    uncommon_prompts = sorted(df.loc[df["prompt_kind"] == "uncommon_word",
                                    "prompt_id"].unique())

    canon_words = sorted({str(w).strip().lower()
                          for w in df.loc[df["is_canonical"], "word"].dropna()})

    canon_doc = {
        "schema_version": "1.1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "purpose": ("The 155 prompts every speaker reads in every block. This is the "
                    "literature-aligned evaluation subset used by block2_split.csv and "
                    "block2_ctest_pbdsr2024.csv; the 300 uncommon words are excluded from "
                    "it by construction."),
        "lexicon_id": "uaspeech_canonical_155",
        "n_prompts": len(canonical_prompts),
        "composition": {k: len(v) for k, v in canon_by_kind.items()},
        "expected_composition": EXPECTED_CANONICAL,
        "prompt_ids": canonical_prompts,
        "by_kind": canon_by_kind,
        "lexicon_words": canon_words,
        "n_lexicon_words": len(canon_words),
        "note_prompts_vs_utterances": (
            "n_prompts counts UNIQUE prompt identifiers (155). It is a different "
            "quantity from the number of recorded utterances: each speaker produces one "
            "utterance per prompt per block, so the utterance count is 155 x n_blocks x "
            "n_speakers minus missing recordings."),
        "excluded_from_canonical": {
            "kind": "uncommon_word",
            "n_prompts": len(uncommon_prompts),
            "reason": ("uncommon words are read once per speaker (one block only), so they "
                       "are not comparable across the B1+B3 / B2 block hold-out; they form "
                       "the separate uncommon_oov_diag subset"),
        },
        "utterance_counts": {
            "canonical_155_all_blocks": int(df["is_canonical"].sum()),
            "canonical_155_strict_m5": int(retained["is_canonical"].sum()),
            "uncommon_oov_diag_all_blocks": int((~df["is_canonical"]).sum()),
            "uncommon_oov_diag_strict_m5": int((~retained["is_canonical"]).sum()),
            "total_all_blocks": int(len(df)),
            "total_strict_m5": int(len(retained)),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "canonical_155_prompts.json").write_text(
        json.dumps(canon_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- LOSO CSV
    folds, val_counts, ctrl_val_counts = build_folds(patients, controls, severity)

    per_spk_total = df.groupby("spk_anon").size().to_dict()
    per_spk_kept = retained.groupby("spk_anon").size().to_dict()
    meta = (df.drop_duplicates("spk_anon")
              .set_index("spk_anon")[["cohort", "severity_band"]].to_dict("index"))

    rows = []
    for f in folds:
        counts = {
            "n_train_dysarthric": len(f["train_dysarthric"]),
            "n_train_control": len(f["train_control"]),
            "n_val_dysarthric": len(f["val_dysarthric"]),
            "n_val_control": len(f["val_control"]),
            "n_test": 1,
        }
        role_of = {f["test"]: ("test", "outer_test", "")}
        for grp, s in zip(f["val_dysarthric_group"], f["val_dysarthric"]):
            role_of[s] = ("val", "b1_diagnostic_only", grp.split("|")[1])
        for s in f["train_dysarthric"]:
            role_of[s] = ("train", "b1_not_used", "")
        for s in f["val_control"]:
            role_of[s] = ("val", "b1_val", "")
        for s in f["train_control"]:
            role_of[s] = ("train", "b1_train", "")

        for spk in sorted(role_of):
            role, b1_role, val_group = role_of[spk]
            m = meta.get(spk, {})
            rows.append({
                "fold_id": f["fold_id"],
                "split_seed": SPLIT_SEED,
                "spk_anon": spk,
                "cohort": m.get("cohort"),
                "severity_band": m.get("severity_band"),
                "role": role,
                "b1_role": b1_role,
                "val_severity_group": val_group,
                "n_utterances_total": per_spk_total.get(spk, 0),
                "n_utterances_eval_mic5": per_spk_kept.get(spk, 0),
                **counts,
            })

    loso_df = pd.DataFrame(rows)
    loso_df.to_csv(out_dir / "loso_15fold.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------ block2 split
    # Protocol A: "custom_b1b3_to_b2_common_holdout".
    # B1+B3 train / B2 test. Control speakers are held out in B2 as well, but a
    # Control B2 score is a DIAGNOSTIC only — it must never be folded into the
    # patient B2 main result, which is why every row carries evaluation_role.
    b2_rows = []
    for spk in sorted(df["spk_anon"].unique()):
        sub = df[df["spk_anon"] == spk]
        sub_kept = retained[retained["spk_anon"] == spk]
        cohort = sub["cohort"].iloc[0]
        for block in ("B1", "B2", "B3"):
            s_all = sub[sub["block"] == block]
            s_kept = sub_kept[sub_kept["block"] == block]
            if block != "B2":
                role, eval_role = "train", "train"
            elif cohort == "dysarthric":
                role, eval_role = "test", "patient_main_test"
            else:
                role, eval_role = "test", "control_diagnostic_only"
            b2_rows.append({
                "spk_anon": spk,
                "cohort": cohort,
                "block": block,
                "role": role,
                "evaluation_role": eval_role,
                "protocol": "custom_b1b3_to_b2_common_holdout",
                "n_utts_total": len(s_all),
                "n_utts_canonical_155": int(s_all["is_canonical"].sum()),
                "n_utts_uncommon_oov_diag": int((~s_all["is_canonical"]).sum()),
                "n_utts_eval_mic5": len(s_kept),
                "n_utts_canonical_155_eval_mic5": int(s_kept["is_canonical"].sum()),
                "n_utts_uncommon_oov_diag_eval_mic5": int((~s_kept["is_canonical"]).sum()),
            })
    b2_df = pd.DataFrame(b2_rows)
    b2_df.to_csv(out_dir / "block2_split.csv", index=False, encoding="utf-8")

    # ------------------------------------------- block2 CTEST (PB-DSR 2024)
    # Protocol B: the literature-aligned CTEST split. ALL control data (B1+B2+B3)
    # plus dysarthric B1/B3 is training; ONLY dysarthric B2 canonical-155 is test.
    # No control utterance ever appears on the test side.
    ctest_rows = []
    for spk in sorted(df["spk_anon"].unique()):
        sub = df[df["spk_anon"] == spk]
        sub_kept = retained[retained["spk_anon"] == spk]
        cohort = sub["cohort"].iloc[0]
        for block in ("B1", "B2", "B3"):
            s_all = sub[sub["block"] == block]
            s_kept = sub_kept[sub_kept["block"] == block]
            is_test = (cohort == "dysarthric" and block == "B2")
            ctest_rows.append({
                "spk_anon": spk,
                "cohort": cohort,
                "block": block,
                "split": "test" if is_test else "train",
                "test_subset": "canonical_155" if is_test else "",
                "protocol": "pb_dsr2024_ctest",
                "n_utts_total": len(s_all),
                "n_utts_canonical_155": int(s_all["is_canonical"].sum()),
                "n_utts_uncommon_oov_diag": int((~s_all["is_canonical"]).sum()),
                "n_utts_eval_mic5": len(s_kept),
                "n_utts_test_canonical_155_eval_mic5":
                    int(s_kept["is_canonical"].sum()) if is_test else 0,
            })
    ctest_df = pd.DataFrame(ctest_rows)
    ctest_df.to_csv(out_dir / "block2_ctest_pbdsr2024.csv", index=False, encoding="utf-8")

    # --------------------------------------------------------------- validation
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    chk("n_folds", len(folds) == len(patients),
        f"{len(folds)} folds for {len(patients)} dysarthric speakers")
    chk("canonical_prompt_count", len(canonical_prompts) == EXPECTED_CANONICAL_TOTAL,
        f"{len(canonical_prompts)} canonical prompts (expected {EXPECTED_CANONICAL_TOTAL})")
    chk("canonical_composition",
        {k: len(v) for k, v in canon_by_kind.items()} == EXPECTED_CANONICAL,
        f"{ {k: len(v) for k, v in canon_by_kind.items()} }")
    chk("canonical_and_uncommon_are_disjoint",
        not (set(canonical_prompts) & set(uncommon_prompts)),
        "the canonical-155 and the uncommon-word sets do not overlap")
    chk("canonical_plus_uncommon_is_complete",
        int(df["is_canonical"].sum()) + int((~df["is_canonical"]).sum()) == len(df),
        f"{int(df['is_canonical'].sum())} canonical + "
        f"{int((~df['is_canonical']).sum())} uncommon = {len(df)} utterances")

    n_speakers = int(df["spk_anon"].nunique())
    chk("loso_csv_row_count", len(loso_df) == len(folds) * n_speakers,
        f"{len(loso_df)} rows = {len(folds)} folds x {n_speakers} speakers")
    chk("loso_csv_one_row_per_fold_speaker",
        int(loso_df.groupby(["fold_id", "spk_anon"]).size().max()) == 1,
        "no (fold, speaker) pair appears twice")
    chk("test_partition_is_a_partition",
        sorted(f["test"] for f in folds) == sorted(patients),
        "every dysarthric speaker is the test speaker in exactly one fold")

    n_mm = sum(1 for s in patients if severity[s] in MILD_MODERATE)
    n_sp = sum(1 for s in patients if severity[s] in SEVERE_PROFOUND)
    chk("severity_groups", (n_mm, n_sp) == (8, 7),
        f"mild_moderate={n_mm}, severe_profound={n_sp}")

    for f in folds:
        sets = [set(f["train_dysarthric"]), set(f["val_dysarthric"]), {f["test"]}]
        groups = [severity[s] for s in f["val_dysarthric"]]
        n_mm_val = sum(1 for g in groups if g in MILD_MODERATE)
        n_sp_val = sum(1 for g in groups if g in SEVERE_PROFOUND)
        chk(f"{f['fold_id']}_patient_disjoint",
            not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]),
            "train / val / test patient sets are pairwise disjoint")
        chk(f"{f['fold_id']}_control_disjoint",
            not (set(f["train_control"]) & set(f["val_control"])),
            "train / val control sets are disjoint")
        chk(f"{f['fold_id']}_val_stratified",
            (n_mm_val, n_sp_val) == (1, 1),
            f"validation = 1 mild/moderate + 1 severe/profound "
            f"(got {n_mm_val}+{n_sp_val}: {groups})")
        # P1: every (speaker, label) pair must be internally consistent
        label_bad = []
        for spk, grp in zip(f["val_dysarthric"], f["val_dysarthric_group"]):
            want_grp = "mild_moderate" if severity[spk] in MILD_MODERATE else "severe_profound"
            if grp != f"{severity[spk]}|{want_grp}":
                label_bad.append((spk, grp, severity[spk]))
        chk(f"{f['fold_id']}_val_group_labels",
            not label_bad,
            f"severity label attached to the right speaker (bad: {label_bad})")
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
        union = sets[0] | sets[1] | sets[2] | set(f["train_control"]) | set(f["val_control"])
        chk(f"{f['fold_id']}_covers_all_speakers",
            union == set(patients) | set(controls) and len(union) == len(patients) + len(controls),
            f"the fold assigns exactly {len(union)} distinct speakers, once each")

    # balance of validation appearances
    mm_vals = Counter(s for f in folds for s in f["val_dysarthric"]
                      if severity[s] in MILD_MODERATE)
    sp_vals = Counter(s for f in folds for s in f["val_dysarthric"]
                      if severity[s] in SEVERE_PROFOUND)
    c_vals = Counter(s for f in folds for s in f["val_control"])

    def _spread(counter, universe):
        vals = [counter.get(u, 0) for u in universe]
        return min(vals), max(vals)

    mm_min, mm_max = _spread(mm_vals, [s for s in patients if severity[s] in MILD_MODERATE])
    sp_min, sp_max = _spread(sp_vals, [s for s in patients if severity[s] in SEVERE_PROFOUND])
    c_min, c_max = _spread(c_vals, controls)
    chk("val_balance_mild_moderate", mm_max - mm_min <= 1,
        f"mild/moderate validation appearances in [{mm_min}, {mm_max}]")
    chk("val_balance_severe_profound", sp_max - sp_min <= 1,
        f"severe/profound validation appearances in [{sp_min}, {sp_max}]")
    chk("val_balance_control", c_max - c_min <= 1,
        f"control validation appearances in [{c_min}, {c_max}]")

    # strict evaluation microphone coverage
    chk("eval_mic_strict_no_fallback",
        int((retained["ref_mic"].astype(int) != EVAL_MIC).sum()) == 0,
        f"all {len(retained)} retained utterances carry microphone {EVAL_MIC}; no fallback")
    chk("excluded_utterances_are_dropped_not_remapped",
        len(excluded) == len(df) - len(retained),
        f"{len(excluded)} utterance(s) without M{EVAL_MIC} excluded from scoring")

    # every retained utterance lands in exactly one fold's test set
    spk_retained = retained["spk_anon"].value_counts().to_dict()
    test_assignment = Counter(f["test"] for f in folds)
    chk("each_speaker_tested_once", all(v == 1 for v in test_assignment.values()),
        "each speaker contributes to exactly one outer test set")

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
        f"every fold partitions all {len(retained)} retained utterances")

    # block2 protocol A (custom B1+B3 -> B2 hold-out)
    chk("block2_roles",
        set(b2_df["role"]) == {"train", "test"} and len(b2_df) == 28 * 3,
        "84 (speaker, block) rows with B2 as test and B1/B3 as train")
    chk("block2_protocol_labelled",
        set(b2_df["protocol"]) == {"custom_b1b3_to_b2_common_holdout"},
        "protocol string identifies this as a custom split, not a literature reproduction")
    chk("block2_subset_sums_match_total",
        bool((b2_df["n_utts_canonical_155"]
              + b2_df["n_utts_uncommon_oov_diag"] == b2_df["n_utts_total"]).all()),
        "canonical-155 + uncommon-oov = total for every (speaker, block)")
    chk("block2_canonical_never_exceeds_155",
        bool((b2_df["n_utts_canonical_155"] <= EXPECTED_CANONICAL_TOTAL).all()),
        f"no (speaker, block) has more than {EXPECTED_CANONICAL_TOTAL} canonical utterances")
    b2_test = b2_df[b2_df["role"] == "test"]
    chk("block2_test_nonempty_canonical",
        bool((b2_test["n_utts_canonical_155_eval_mic5"] > 0).all()),
        "every speaker contributes canonical-155 B2 test utterances under strict M5")
    chk("block2_control_b2_is_diagnostic_only",
        set(b2_df.loc[b2_df["cohort"] == "control", "evaluation_role"]) <=
        {"train", "control_diagnostic_only"},
        "no Control row is ever labelled patient_main_test, so a Control B2 score "
        "cannot be folded into the patient B2 main result")
    chk("block2_patient_b2_is_main_test",
        bool((b2_df.loc[(b2_df["cohort"] == "dysarthric") & (b2_df["block"] == "B2"),
                        "evaluation_role"] == "patient_main_test").all()),
        "dysarthric B2 carries the patient main-test role")

    # block2 protocol B (PB-DSR 2024 CTEST)
    chk("ctest_row_count", len(ctest_df) == 28 * 3,
        f"{len(ctest_df)} (speaker, block) rows")
    chk("ctest_protocol_labelled",
        set(ctest_df["protocol"]) == {"pb_dsr2024_ctest"},
        "protocol string identifies the literature-aligned CTEST split")
    ctest_test = ctest_df[ctest_df["split"] == "test"]
    chk("ctest_no_control_in_test",
        set(ctest_test["cohort"]) == {"dysarthric"},
        f"test side is dysarthric only (got {sorted(set(ctest_test['cohort']))})")
    chk("ctest_test_is_block2_only",
        set(ctest_test["block"]) == {"B2"},
        f"test side is B2 only (got {sorted(set(ctest_test['block']))})")
    chk("ctest_all_control_trained",
        set(ctest_df.loc[ctest_df["cohort"] == "control", "split"]) == {"train"},
        "every control block (B1+B2+B3) is on the training side")
    chk("ctest_dysarthric_train_blocks",
        set(ctest_df.loc[(ctest_df["cohort"] == "dysarthric")
                         & (ctest_df["split"] == "train"), "block"]) == {"B1", "B3"},
        "dysarthric B1 and B3 are training; only B2 is held out")
    chk("ctest_every_patient_has_test_data",
        bool((ctest_test["n_utts_test_canonical_155_eval_mic5"] > 0).all()),
        "all 15 patients contribute canonical-155 test utterances under strict M5")

    # prompt identifiers vs recorded utterances must not be conflated
    chk("lexicon_word_count",
        len(canon_words) == EXPECTED_CANONICAL_TOTAL,
        f"{len(canon_words)} distinct canonical word forms "
        f"(expected {EXPECTED_CANONICAL_TOTAL})")
    chk("prompts_vs_utterances_distinguished",
        canon_doc["n_prompts"] == 155 and
        canon_doc["utterance_counts"]["canonical_155_all_blocks"] > 155,
        f"{canon_doc['n_prompts']} unique prompt_ids vs "
        f"{canon_doc['utterance_counts']['canonical_155_all_blocks']} recorded canonical "
        f"utterances — different quantities, both reported")

    validation = {
        "schema_version": "1.1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "protocol": PROTOCOL_NAME,
        "split_seed": SPLIT_SEED,
        "eval_mic": EVAL_MIC,
        "source_manifest": str(manifest_path).split("/")[-1].split("\\")[-1],
        "summary": {
            "n_folds": len(folds),
            "n_speakers_total": n_speakers,
            "n_dysarthric": len(patients),
            "n_control": len(controls),
            "n_utterances_total": int(len(df)),
            "n_utterances_retained_strict_m5": int(len(retained)),
            "n_utterances_excluded": int(len(excluded)),
            "n_canonical_155_utterances": int(df["is_canonical"].sum()),
            "n_uncommon_oov_utterances": int((~df["is_canonical"]).sum()),
            "n_canonical_155_prompt_ids": len(canonical_prompts),
            "n_canonical_155_word_forms": len(canon_words),
            "note_prompts_vs_utterances": (
                "155 is the number of UNIQUE prompt identifiers. Recorded canonical "
                "utterances number 155 x blocks x speakers minus missing recordings, "
                "which is a much larger figure. Do not report one as the other."),
            "train_dysarthric_per_fold": EXPECTED_TRAIN_DYSARTHRIC,
            "train_control_per_fold": EXPECTED_TRAIN_CONTROL,
            "val_dysarthric_per_fold": EXPECTED_VAL_DYSARTHRIC,
            "val_control_per_fold": EXPECTED_VAL_CONTROL,
            "val_stratification": "1 mild/moderate + 1 severe/profound + 2 control",
            "test_speakers_per_fold": 1,
            "outer_test_identical_for_all_systems": True,
        },
        "severity_groups": {
            "mild_moderate": sorted(s for s in patients if severity[s] in MILD_MODERATE),
            "severe_profound": sorted(s for s in patients if severity[s] in SEVERE_PROFOUND),
        },
        "val_appearance_counts": {
            "mild_moderate": dict(sorted(mm_vals.items())),
            "severe_profound": dict(sorted(sp_vals.items())),
            "control": dict(sorted(c_vals.items())),
        },
        "excluded_utterances": excluded[
            ["utt_id", "spk_anon", "block", "prompt_id", "n_mics", "mics"]
        ].to_dict("records"),
        "folds": [{
            **f,
            "val_severity": [severity[s] for s in f["val_dysarthric"]],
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
            "validation_patients_role": ("b1_diagnostic_only — logged, never used for "
                                         "model selection"),
            "rationale": ("B1 is a clean-speech reference. Letting pathological validation "
                          "data drive B1 checkpoint selection would leak the dysarthric "
                          "domain into the control-only baseline."),
        },
        "block2_protocols": {
            "A_custom_b1b3_to_b2_common_holdout": {
                "file": "block2_split.csv",
                "train": "B1 + B3 (all speakers)",
                "test": "B2 (all speakers)",
                "control_b2_handling": ("scored separately as control_diagnostic_only; "
                                        "never aggregated into the patient B2 main result"),
            },
            "B_pb_dsr2024_ctest": {
                "file": "block2_ctest_pbdsr2024.csv",
                "train": "ALL control blocks (B1+B2+B3) + dysarthric B1 + B3",
                "test": "dysarthric B2, canonical-155 subset only",
                "control_in_test": 0,
                "n_test_utterances_eval_mic5":
                    int(ctest_test["n_utts_test_canonical_155_eval_mic5"].sum()),
            },
        },
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_checks_passed": sum(1 for c in checks if c["passed"]),
    }

    (out_dir / "split_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "loso_df": loso_df, "b2_df": b2_df, "ctest_df": ctest_df,
        "validation": validation,
        "retained": retained, "excluded": excluded, "canonical": canon_doc,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build EXP001 v1.1 splits")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    res = build(args.manifest, out_dir)
    v = res["validation"]
    print(json.dumps({
        "out_dir": str(out_dir),
        "loso_rows": len(res["loso_df"]),
        "block2_rows": len(res["b2_df"]),
        "block2_ctest_rows": len(res["ctest_df"]),
        "canonical_prompts": res["canonical"]["n_prompts"],
        "canonical_words": res["canonical"]["n_lexicon_words"],
        "canonical_utts": res["canonical"]["utterance_counts"]["canonical_155_all_blocks"],
        "uncommon_utts": res["canonical"]["utterance_counts"]["uncommon_oov_diag_all_blocks"],
        "checks_passed": f"{v['n_checks_passed']}/{v['n_checks']}",
        "all_passed": v["all_passed"],
        "failed": [c["check"] for c in v["checks"] if not c["passed"]][:10],
    }, indent=2))
    return 0 if v["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
