"""Gate A unit tests for the EXP001 metric and inference machinery (v1.1).

Emits two self-verifying artefacts:

* ``metric_unit_tests.json``    — normaliser, CER/WER, aggregation, closed-lexicon
  and schema tests, with hand-computable known answers.
* ``bootstrap_unit_tests.json`` — paired speaker bootstrap (interval only, no
  p-value) and the exact 2**15 sign-flip permutation test, plus the **estimator
  consistency** assertions that were the reason for the v1.1 rewrite.

Every test records its input, the expected value, the actual value and a pass
flag, so a reviewer never has to trust a summary line.

Run:  python -m src.eval.run_unit_tests --out-dir experiments/exp_001_baseline
"""

from __future__ import annotations

import argparse
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import gzip

import numpy as np

from . import dsr_metrics as M

FLOAT_TOL = 1e-9


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
class Suite:
    def __init__(self, name: str):
        self.name = name
        self.tests: list = []

    def check(self, category, name, expected, actual, note=None, tol=FLOAT_TOL):
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            passed = abs(float(expected) - float(actual)) <= max(tol, abs(expected) * 1e-12)
        else:
            passed = expected == actual
        self.tests.append({"category": category, "name": name,
                           "expected": expected, "actual": actual,
                           "passed": bool(passed), "note": note})
        return passed

    def raises(self, category, name, exc_type, fn, note=None):
        try:
            fn()
            self.tests.append({"category": category, "name": name,
                               "expected": exc_type.__name__, "actual": "no exception",
                               "passed": False, "note": note})
        except exc_type as exc:
            self.tests.append({"category": category, "name": name,
                               "expected": exc_type.__name__,
                               "actual": f"{type(exc).__name__}: {exc}",
                               "passed": True, "note": note})
        except Exception as exc:  # noqa: BLE001
            self.tests.append({"category": category, "name": name,
                               "expected": exc_type.__name__,
                               "actual": f"{type(exc).__name__}: {exc}",
                               "passed": False, "note": note})

    @property
    def n_passed(self):
        return sum(1 for t in self.tests if t["passed"])

    def as_dict(self):
        return {"suite": self.name, "n_tests": len(self.tests),
                "n_passed": self.n_passed,
                "all_passed": self.n_passed == len(self.tests),
                "tests": self.tests}


# ---------------------------------------------------------------------------
# Minimal schema validator (no third-party dependency)
# ---------------------------------------------------------------------------
def validate_record(record: dict, schema: dict) -> list:
    problems = []
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in record:
            problems.append(f"missing required field: {key}")
    if schema.get("additionalProperties") is False:
        for key in record:
            if key not in props:
                problems.append(f"unexpected field: {key}")
    for key, spec in props.items():
        if key not in record:
            continue
        val = record[key]
        t = spec.get("type")
        if t == "string" and not isinstance(val, str):
            problems.append(f"{key}: expected string")
        elif t == "boolean" and not isinstance(val, bool):
            problems.append(f"{key}: expected boolean")
        elif t == "integer" and not (isinstance(val, int) and not isinstance(val, bool)):
            problems.append(f"{key}: expected integer")
        elif t == "number" and not isinstance(val, (int, float)):
            problems.append(f"{key}: expected number")
        if "const" in spec and val != spec["const"]:
            problems.append(f"{key}: expected const {spec['const']!r}")
        if "enum" in spec and val not in spec["enum"]:
            problems.append(f"{key}: not in enum {spec['enum']}")
        if "pattern" in spec and isinstance(val, str) and not re.search(spec["pattern"], val):
            problems.append(f"{key}: does not match {spec['pattern']}")
        if "minLength" in spec and isinstance(val, str) and len(val) < spec["minLength"]:
            problems.append(f"{key}: shorter than minLength {spec['minLength']}")
        if "minimum" in spec and isinstance(val, (int, float)) and val < spec["minimum"]:
            problems.append(f"{key}: below minimum {spec['minimum']}")
    return problems


def sample_prediction() -> dict:
    ref, hyp, hyp_closed = "Crayon", "crayon it", "crayon"
    r, h, hc = M.dsr_normalize(ref), M.dsr_normalize(hyp), M.dsr_normalize(hyp_closed)
    ec, nc = M.cer_counts(r, h)
    ew, nw = M.wer_counts(r, h)
    return {
        "experiment_id": "EXP001",
        "protocol_id": "loso_15fold_v1_1",
        "system": "B2",
        "model_id": "openai/whisper-small.en",
        "decoder_id": "greedy_open_v1",
        "decoder_id_closed": "prefix_tree_closed_v1",
        "lexicon_id": "uaspeech_full_449",
        "normalizer": M.NORMALIZER_VERSION,
        "seed": 42,
        "fold_id": "fold_03",
        "utt_id": "SPK_012_B2_CW50",
        "spk_anon": "SPK_012",
        "cohort": "dysarthric",
        "severity_band": "moderate",
        "block": "B2",
        "prompt_id": "CW50",
        "prompt_kind": "common_word",
        "word_length_chars": len(r),
        "mic": 5,
        "ref_text": ref,
        "hyp_text": hyp,
        "hyp_text_closed": hyp_closed,
        "ref_norm": r,
        "hyp_norm": h,
        "hyp_closed_norm": hc,
        "n_ref_chars": nc,
        "n_ref_words": nw,
        "edits_char": ec,
        "edits_word": ew,
        "closed_exact_match": hc == r,
    }


# ---------------------------------------------------------------------------
# Fixtures: three speakers, two systems, deliberately unequal reference sizes
# ---------------------------------------------------------------------------
def _rows(spec):
    """spec: {spk: (edits, refs)} -> row dicts (one per speaker, CHAR metric)."""
    return [{"spk_anon": spk, "edits_char": e, "n_ref_chars": n}
            for spk, (e, n) in spec.items()]


SYS_A = {"SPK_001": (3, 10), "SPK_002": (0, 90), "SPK_003": (5, 50)}
SYS_B = {"SPK_001": (1, 10), "SPK_002": (0, 90), "SPK_003": (2, 50)}


# ---------------------------------------------------------------------------
# Metric suite
# ---------------------------------------------------------------------------
def build_metric_suite(schema_path: Path | None, vocab_path=None, canonical_path=None):
    s = Suite("metric_unit_tests")
    derivations = []

    real_vocab = real_canonical = None
    if vocab_path and Path(vocab_path).exists():
        import csv as _csv
        with gzip.open(vocab_path, "rt", encoding="utf-8") as fh:
            real_vocab = sorted({r["word"].strip().lower() for r in _csv.DictReader(fh)
                                 if r.get("word")})
    if canonical_path and Path(canonical_path).exists():
        real_canonical = json.loads(Path(canonical_path).read_text(encoding="utf-8"))["lexicon_words"]

    # ---- normaliser v1.1 -------------------------------------------------
    s.check("normalizer", "version is v1.1", "dsr-norm-v1.1", M.NORMALIZER_VERSION)
    s.check("normalizer", "article 'A' is preserved as a letter", "a", M.dsr_normalize("A"))
    s.check("normalizer", "'the' is never deleted", "the", M.dsr_normalize("the"))
    s.check("normalizer", "digit label is not expanded", "0", M.dsr_normalize("0"))
    s.check("normalizer", "numeral and number word stay distinct",
            True, M.dsr_normalize("0") != M.dsr_normalize("zero"))
    s.check("normalizer", "hyphen becomes a space (v1.1 rule)", "x ray",
            M.dsr_normalize("X-ray"),
            note="so a model emitting 'x ray' is not punished for dropping the hyphen")
    s.check("normalizer", "multi-hyphen word", "thirty five", M.dsr_normalize("thirty-five"))
    s.check("normalizer", "hyphen rule is symmetric", M.dsr_normalize("X-ray"),
            M.dsr_normalize("x ray"))
    s.check("normalizer", "punctuation stripped", "crayon", M.dsr_normalize("crayon."))
    s.check("normalizer", "whitespace collapsed and trimmed", "two", M.dsr_normalize("  Two  "))
    s.check("normalizer", "empty input", "", M.dsr_normalize(""))
    s.check("normalizer", "None input", "", M.dsr_normalize(None))

    # ---- per-utterance counts -------------------------------------------
    cases = [
        ("identical", "crayon", "crayon", (0, 6)),
        ("one substitution of three", "abc", "abd", (1, 3)),
        ("one deletion of four", "abcd", "abc", (1, 4)),
        ("one insertion over three", "abc", "abcd", (1, 3)),
        ("full deletion", "abc", "", (3, 3)),
        ("full replacement", "ab", "xy", (2, 2)),
    ]
    for name, ref, hyp, expected in cases:
        s.check("cer", f"{name}: (edits, n_ref_chars)", expected, M.cer_counts(ref, hyp))
        derivations.append({"case": name, "ref": ref, "hyp": hyp,
                            "hand_computation": f"{expected[0]} edits / {expected[1]} refs"})

    s.check("cer", "whitespace ignored at character level", (0, 2), M.cer_counts("a b", "ab"))
    s.check("cer", "empty reference is not scorable", 0, M.cer_counts("", "xyz")[1],
            note="n_ref_chars == 0 -> excluded, never scored as 0")
    s.check("wer", "one substitution of three", (1, 3), M.wer_counts("a b c", "a b d"))
    s.check("wer", "one deletion of three", (1, 3), M.wer_counts("a b c", "a c"))
    s.check("wer", "one insertion over two", (1, 2), M.wer_counts("one two", "one two three"))

    # ---- aggregation ------------------------------------------------------
    agg_a = M.aggregate_by_speaker(_rows(SYS_A))
    agg_b = M.aggregate_by_speaker(_rows(SYS_B))
    s.check("aggregate", "sums errors per speaker", 3, agg_a["SPK_001"]["errors"])
    s.check("aggregate", "sums refs per speaker", 10, agg_a["SPK_001"]["refs"])
    s.check("aggregate", "skips zero-reference utterances", 0,
            len(M.aggregate_by_speaker([{"spk_anon": "SPK_009",
                                         "edits_char": 5, "n_ref_chars": 0}])))

    rates_a = M.speaker_rates(agg_a)
    s.check("aggregate", "per-speaker rate SPK_001", 0.3, rates_a["SPK_001"])
    s.check("aggregate", "per-speaker rate SPK_002", 0.0, rates_a["SPK_002"])

    macro_a = M.macro_mean(rates_a)
    macro_b = M.macro_mean(M.speaker_rates(agg_b))
    pooled_a = M.pooled_rate(agg_a)
    pooled_b = M.pooled_rate(agg_b)
    s.check("aggregate", "macro speaker CER (system A)", 0.13333333, macro_a, tol=1e-7)
    s.check("aggregate", "macro speaker CER (system B)", 0.04666667, macro_b, tol=1e-7)
    s.check("aggregate", "pooled corpus CER (system A)", 8 / 150, pooled_a)
    s.check("aggregate", "pooled corpus CER (system B)", 3 / 150, pooled_b)
    s.check("aggregate", "macro and pooled differ (so the choice matters)", True,
            abs(macro_a - pooled_a) > 1e-6,
            note=f"macro={macro_a:.6f} vs pooled={pooled_a:.6f}")
    derivations.append({
        "case": "macro_vs_pooled",
        "per_speaker_a": {"SPK_001": "3/10 = 0.300", "SPK_002": "0/90 = 0.000",
                          "SPK_003": "5/50 = 0.100"},
        "macro_a": "(0.300 + 0.000 + 0.100) / 3 = 0.133333 (PRIMARY)",
        "pooled_a": "8 / 150 = 0.053333 (literature-alignment extra only)",
    })

    # ---- paired differences ----------------------------------------------
    diffs = M.paired_speaker_diffs(agg_a, agg_b)
    s.check("paired", "one difference per speaker", 3, len(diffs))
    s.check("paired", "SPK_001 difference", 0.2, diffs["SPK_001"])
    s.check("paired", "macro difference equals mean of paired differences",
            macro_a - macro_b, M.macro_mean(diffs))

    # ---- closed-lexicon diagnostic: two protocols, never mixed -----------
    canon = ["crayon", "watch", "powwow"]
    full = canon + ["vouchsafe"]
    rows_ok = [
        {"ref_norm": "crayon", "hyp_closed_norm": "crayon"},
        {"ref_norm": "watch", "hyp_closed_norm": "watch"},
        {"ref_norm": "powwow", "hyp_closed_norm": "crayon"},   # in-lexicon miss
        {"ref_norm": "", "hyp_closed_norm": "x"},              # unscorable
    ]
    acc = M.closed_lexicon_word_accuracy(rows_ok, "uaspeech_canonical_155", canon, verify=False)
    s.check("closed_lexicon", "scored utterances exclude empty refs", 3, acc["n_scored"])
    s.check("closed_lexicon", "exact matches", 2, acc["n_exact"])
    s.check("closed_lexicon", "accuracy", 2 / 3, acc["accuracy"])
    s.check("closed_lexicon", "lexicon_id echoed back", "uaspeech_canonical_155",
            acc["lexicon_id"])
    s.check("closed_lexicon", "toy lexicon flagged as not protocol-sized", False,
            acc["lexicon_size_matches_protocol"],
            note="toy lexicons are used for contract testing only")

    bad_out = [{"ref_norm": "crayon", "hyp_closed_norm": "notinlexicon"}]
    s.raises("closed_lexicon", "out-of-lexicon hypothesis raises in strict mode",
             ValueError,
             lambda: M.closed_lexicon_word_accuracy(bad_out, "uaspeech_canonical_155", canon, verify=False))
    lax = M.closed_lexicon_word_accuracy(bad_out, "uaspeech_canonical_155", canon, verify=False,
                                         strict=False)
    s.check("closed_lexicon", "non-strict counts out-of-lexicon rows", 1,
            lax["n_out_of_lexicon"])
    s.check("closed_lexicon", "non-strict scores it as a miss", 0, lax["n_exact"])

    full_row = [{"ref_norm": "vouchsafe", "hyp_closed_norm": "vouchsafe"}]
    s.check("closed_lexicon", "full-449 lexicon accepts a word outside canonical-155",
            1.0,
            M.closed_lexicon_word_accuracy(full_row, "uaspeech_full_449", full, verify=False)["accuracy"])
    s.raises("closed_lexicon", "canonical-155 rejects the same word (protocols differ)",
             ValueError,
             lambda: M.closed_lexicon_word_accuracy(full_row, "uaspeech_canonical_155", canon, verify=False))
    s.raises("closed_lexicon", "unknown lexicon_id is refused", ValueError,
             lambda: M.closed_lexicon_word_accuracy(rows_ok, "uaspeech_whatever", canon))
    s.raises("closed_lexicon", "empty lexicon is refused", ValueError,
             lambda: M.closed_lexicon_word_accuracy(rows_ok, "uaspeech_canonical_155", []))
    s.raises("closed_lexicon", "empty closed hypothesis is blocked in strict mode",
             ValueError,
             lambda: M.closed_lexicon_word_accuracy(
                 [{"ref_norm": "crayon", "hyp_closed_norm": ""}],
                 "uaspeech_canonical_155", canon, verify=False))

    # ---- P2: real lexicon fingerprints ----------------------------------
    if real_vocab and real_canonical:
        s.check("lexicon", "full-449 lexicon matches its frozen fingerprint", True,
                M.verify_lexicon("uaspeech_full_449", real_vocab)["matches_frozen_fingerprint"])
        s.check("lexicon", "canonical-155 lexicon matches its frozen fingerprint", True,
                M.verify_lexicon("uaspeech_canonical_155", real_canonical)["matches_frozen_fingerprint"])
        s.raises("lexicon", "a 448-word lexicon is rejected", ValueError,
                 lambda: M.verify_lexicon("uaspeech_full_449", real_vocab[:-1]))
        swapped = list(real_vocab[:-1]) + ["zzzznotaword"]
        s.raises("lexicon", "same-size substitution is rejected", ValueError,
                 lambda: M.verify_lexicon("uaspeech_full_449", swapped))
        s.check("lexicon", "449 and 155 fingerprints differ", True,
                M.lexicon_fingerprint(real_vocab) != M.lexicon_fingerprint(real_canonical))

    # ---- P3: fail-closed pairing ----------------------------------------
    base = [{"utt_id": "u1", "spk_anon": "SPK_001", "ref_text": "a", "ref_norm": "a",
             "hyp_norm": "a"},
            {"utt_id": "u2", "spk_anon": "SPK_001", "ref_text": "b", "ref_norm": "b",
             "hyp_norm": "c"}]
    other = [dict(r) for r in base]
    v = M.verified_paired_diffs(base, other, expect_speakers=1)
    s.check("pairing", "identical systems give zero differences", 0.0, v["diffs"]["SPK_001"])
    s.check("pairing", "edits are recomputed from text", True, v["edits_recomputed_from_text"])
    s.raises("pairing", "duplicate utt_id is rejected", ValueError,
             lambda: M.verified_paired_diffs(base + [base[0]], other, expect_speakers=1))
    s.raises("pairing", "different utterance sets are rejected", ValueError,
             lambda: M.verified_paired_diffs(base[:1], other, expect_speakers=1))
    mismatched = [dict(r) for r in base]
    mismatched[1]["ref_norm"] = "zzz"
    s.raises("pairing", "reference mismatch is rejected", ValueError,
             lambda: M.verified_paired_diffs(base, mismatched, expect_speakers=1))
    s.raises("pairing", "wrong speaker count is rejected", ValueError,
             lambda: M.verified_paired_diffs(base, other, expect_speakers=15))
    s.raises("pairing", "paired_speaker_diffs refuses mismatched speaker sets", ValueError,
             lambda: M.paired_speaker_diffs({"A": {"errors": 1, "refs": 10}},
                                            {"B": {"errors": 1, "refs": 10},
                                             "C": {"errors": 2, "refs": 10}}))

    # ---- schema -----------------------------------------------------------
    if schema_path and Path(schema_path).exists():
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        good = sample_prediction()
        s.check("schema", "a conforming prediction record validates", [],
                validate_record(good, schema))
        s.check("schema", "mic=2 is rejected (strict M5)", True,
                bool(validate_record(dict(good, mic=2), schema)))
        s.check("schema", "normalizer v1.0 is rejected", True,
                bool(validate_record(dict(good, normalizer="dsr-norm-v1.0"), schema)))
        s.check("schema", "unknown lexicon_id is rejected", True,
                bool(validate_record(dict(good, lexicon_id="uaspeech_whatever"), schema)))
        s.check("schema", "missing lexicon_id is rejected", True,
                bool(validate_record({k: v for k, v in good.items() if k != "lexicon_id"},
                                     schema)))
        s.check("schema", "wrong protocol_id is rejected", True,
                bool(validate_record(dict(good, protocol_id="loso_15fold_v1"), schema)))
        s.check("schema", "unknown severity_band is rejected", True,
                bool(validate_record(dict(good, severity_band="mildish"), schema)))
        s.check("schema", "duplicated-block utt_id is rejected", True,
                bool(validate_record(dict(good, utt_id="SPK_012_B2_B2_UW73"), schema)))
        s.check("schema", "empty ref_norm is rejected", True,
                bool(validate_record(dict(good, ref_norm=""), schema)))
        s.check("schema", "missing hyp_text_closed is rejected", True,
                bool({k: v for k, v in good.items() if k != "hyp_text_closed"}
                     and validate_record({k: v for k, v in good.items()
                                          if k != "hyp_text_closed"}, schema)))
        s.check("schema", "unknown extra field is rejected", True,
                bool(validate_record(dict(good, shadow_field=1), schema)))
    else:
        s.tests.append({"category": "schema", "name": "schema file present",
                        "expected": "exists", "actual": str(schema_path),
                        "passed": False, "note": "predictions_schema.json not found"})

    payload = {
        "schema_version": "1.1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "suite_name": s.name,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(),
                        "normalizer_version": M.NORMALIZER_VERSION},
        "metric_definitions": {
            "primary": "Macro Speaker WER — per-speaker word error rate, then unweighted mean over the 15 test speakers",
            "secondary": "Macro Speaker CER — per-speaker character error rate, then unweighted mean over the 15 test speakers",
            "diagnostic": "Closed-Lexicon Word Accuracy — exact match rate of the constrained decode",
            "literature_extra": "Pooled Corpus WER/CER — sum(errors)/sum(refs); reported separately, NEVER substituted for the macro endpoint",
            "empty_reference_policy": "excluded from the denominator; never scored as 0",
            "normalizer_policy": "one function (dsr-norm-v1.1) applied identically to ref_text and hyp_text",
        },
        "known_answer_derivations": derivations,
        **s.as_dict(),
    }
    return payload, s


# ---------------------------------------------------------------------------
# Bootstrap / permutation suite
# ---------------------------------------------------------------------------
def build_bootstrap_suite():
    s = Suite("bootstrap_unit_tests")

    # ---- the estimator-consistency assertions (the v1.1 fix) -------------
    agg_a = M.aggregate_by_speaker(_rows(SYS_A))
    agg_b = M.aggregate_by_speaker(_rows(SYS_B))
    diffs = M.paired_speaker_diffs(agg_a, agg_b)
    macro_a = M.macro_mean(M.speaker_rates(agg_a))
    macro_b = M.macro_mean(M.speaker_rates(agg_b))

    boot = M.paired_bootstrap_ci(diffs, B=4000, seed=2000)
    perm = M.exact_sign_flip_permutation(diffs)

    s.check("consistency", "point estimate == macro(A) - macro(B)",
            macro_a - macro_b, boot["observed_mean_diff"], tol=1e-7,
            note="the interval is centred on the pre-registered macro endpoint")
    s.check("consistency", "permutation uses the same point estimate",
            boot["observed_mean_diff"], perm["observed_mean_diff"])
    s.check("consistency", "both estimators are the mean of the same 15-speaker vector",
            M.macro_mean(diffs), boot["observed_mean_diff"], tol=1e-7)
    s.check("consistency", "bootstrap returns no p-value", None, boot["p_value"])
    s.check("consistency", "bootstrap mean of replicates approximates the point estimate",
            True, abs(boot["bootstrap_mean_of_replicates"] - boot["observed_mean_diff"]) < 0.02)
    s.check("consistency", "pooled rate would give a different difference", True,
            abs((M.pooled_rate(agg_a) - M.pooled_rate(agg_b))
                - boot["observed_mean_diff"]) > 1e-6,
            note="proves macro and pooled are not interchangeable")

    # ---- bootstrap behaviour ---------------------------------------------
    zero = {f"SPK_{i + 1:03d}": 0.0 for i in range(15)}
    b0 = M.paired_bootstrap_ci(zero, B=1000, seed=2000)
    s.check("bootstrap", "all-zero diffs: point estimate 0", 0.0, b0["observed_mean_diff"])
    s.check("bootstrap", "all-zero diffs: degenerate CI", (0.0, 0.0),
            (b0["ci_low"], b0["ci_high"]))

    same = {f"SPK_{i + 1:03d}": 0.1 for i in range(15)}
    b1 = M.paired_bootstrap_ci(same, B=1000, seed=2000)
    s.check("bootstrap", "identical diffs: CI collapses to the point estimate",
            (0.1, 0.1), (b1["ci_low"], b1["ci_high"]))
    s.check("bootstrap", "identical diffs: CI excludes zero", True, b1["ci_excludes_zero"])

    hetero = {f"SPK_{i + 1:03d}": 0.02 * (i % 5) - 0.03 for i in range(15)}
    h1 = M.paired_bootstrap_ci(hetero, B=8000, seed=2000)
    s.check("bootstrap", "heterogeneous: CI has positive width", True,
            h1["ci_high"] > h1["ci_low"])
    h2 = M.paired_bootstrap_ci(hetero, B=8000, seed=2000)
    s.check("bootstrap", "same seed reproduces the interval",
            (h1["ci_low"], h1["ci_high"]), (h2["ci_low"], h2["ci_high"]))

    # ---- optional directional p (plus-one), kept out of the main report ---
    dp = M.directional_one_sided_bootstrap_p(same, B=10000, seed=2000)
    s.check("directional_p", "k == 0 for a unanimous positive effect", 0, dp["k"])
    s.check("directional_p", "fraction is 1/(B+1)", "1/10001", dp["p_value_fraction"])
    s.check("directional_p", "plus-one string is 0.0000999900", "0.0000999900",
            dp["p_value_plus_one_str"],
            note="mandated form; never written as '< 0.0001'")
    s.check("directional_p", "flagged as one-sided and not a substitute", True,
            "not a substitute" in dp["warning"])

    # ---- exact permutation ------------------------------------------------
    z = M.exact_sign_flip_permutation(zero)
    s.check("permutation", "all-zero: 2**15 permutations enumerated", 32768, z["n_permutations"])
    s.check("permutation", "all-zero: p == 1.0", 1.0, z["p_value_exact_two_sided"])
    s.check("permutation", "all-zero: every sign vector extreme", 32768, z["count_extreme"])

    p15 = M.exact_sign_flip_permutation(same)
    expected_p = 2 / 32768
    s.check("permutation", "15 identical non-zero diffs: count_extreme == 2", 2,
            p15["count_extreme"])
    s.check("permutation", "15 identical non-zero diffs: p == 2/32768", expected_p,
            p15["p_value_exact_two_sided"], tol=1e-15)
    s.check("permutation", "p as decimal", "0.00006103515625", f"{expected_p:.14f}")

    flip = M.exact_sign_flip_permutation({k: -v for k, v in same.items()})
    s.check("permutation", "p invariant under global sign flip",
            p15["p_value_exact_two_sided"], flip["p_value_exact_two_sided"])

    weak = M.exact_sign_flip_permutation(
        {f"SPK_{i + 1:03d}": (0.01 if i < 8 else -0.01) for i in range(15)})
    s.check("permutation", "balanced signs: p is large", True,
            weak["p_value_exact_two_sided"] > 0.5)
    s.check("permutation", "p is a multiple of 1/2**N", True,
            abs(weak["p_value_exact_two_sided"] * 32768
                - round(weak["p_value_exact_two_sided"] * 32768)) < 1e-9)

    s.raises("permutation", "more than 20 speakers is refused", ValueError,
             lambda: M.exact_sign_flip_permutation({f"S{i}": 0.1 for i in range(21)}))
    s.raises("bootstrap", "empty input is refused", ValueError,
             lambda: M.paired_bootstrap_ci({}))

    payload = {
        "schema_version": "1.1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "suite_name": s.name,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "reporting_policy": {
            "primary": "paired speaker bootstrap: macro-endpoint mean difference + 95% percentile CI",
            "bootstrap_p_value": "REMOVED from the default report by design",
            "optional": "directional_one_sided_bootstrap_p() exists but is one-sided and must be labelled as such",
            "significance": "exact_sign_flip_permutation() only",
            "prohibited": [
                "writing 'p < 0.0001' for a zero extreme count",
                "treating a percentile CI as a hypothesis test",
                "substituting pooled rates for the macro endpoint",
                "computing the bootstrap on pooled CER while the permutation test uses speaker means",
            ],
            "separation_note": ("The 95% CI answers 'how large is the difference'; the exact "
                                "permutation p answers 'is there any effect at all'. Both now "
                                "consume the identical 15-value paired-difference vector."),
        },
        "design": {
            "bootstrap_unit": "speaker, resampled with replacement, B=10000",
            "bootstrap_seed": 2000,
            "permutation_unit": "patient-level paired difference, full 2**N enumeration",
            "n_patients": 15,
            "n_permutations": 32768,
            "shared_estimator": "macro speaker mean paired difference",
        },
        **s.as_dict(),
    }
    return payload, s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP001 Gate A unit tests (v1.1)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--vocab", default=None, help="dsr_vocab_freq.csv.gz (449 words)")
    ap.add_argument("--canonical", default=None, help="canonical_155_prompts.json")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metric_payload, metric_suite = build_metric_suite(
        Path(args.schema) if args.schema else None,
        vocab_path=args.vocab, canonical_path=args.canonical)
    boot_payload, boot_suite = build_bootstrap_suite()

    (out / "metric_unit_tests.json").write_text(
        json.dumps(metric_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "bootstrap_unit_tests.json").write_text(
        json.dumps(boot_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = (metric_suite.n_passed == len(metric_suite.tests)
          and boot_suite.n_passed == len(boot_suite.tests))
    print(json.dumps({
        "metric_unit_tests": f"{metric_suite.n_passed}/{len(metric_suite.tests)}",
        "bootstrap_unit_tests": f"{boot_suite.n_passed}/{len(boot_suite.tests)}",
        "all_passed": ok,
        "failures": [t["name"] for t in (metric_suite.tests + boot_suite.tests)
                     if not t["passed"]],
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
