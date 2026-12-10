"""Gate A unit tests for the EXP001 metric and inference machinery.

Emits two self-verifying artefacts:

* ``metric_unit_tests.json``    — normaliser, CER/WER and schema tests with
  hand-computable known answers.
* ``bootstrap_unit_tests.json`` — paired speaker-cluster bootstrap (plus-one
  p-value) and the exact 2**15 sign-flip permutation test.

Every test records its input, the expected value, the actual value and a pass
flag, so a reviewer never has to trust a summary line.

Run:  python -m src.eval.run_unit_tests --out-dir experiments/exp_001_baseline
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import dsr_metrics as M

FLOAT_TOL = 1e-9


# ---------------------------------------------------------------------------
# Tiny assertion harness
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
        self.tests.append({
            "category": category,
            "name": name,
            "expected": expected,
            "actual": actual,
            "passed": bool(passed),
            "note": note,
        })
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
        return {
            "suite": self.name,
            "n_tests": len(self.tests),
            "n_passed": self.n_passed,
            "all_passed": self.n_passed == len(self.tests),
            "tests": self.tests,
        }


# ---------------------------------------------------------------------------
# Minimal schema validator (no third-party jsonschema dependency)
# ---------------------------------------------------------------------------
def validate_record(record: dict, schema: dict) -> list:
    """Return a list of human-readable violations (empty list == valid)."""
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
        if "exclusiveMinimum" in spec and isinstance(val, (int, float)) and val <= spec["exclusiveMinimum"]:
            problems.append(f"{key}: not above exclusiveMinimum {spec['exclusiveMinimum']}")
    return problems


def sample_prediction() -> dict:
    ref = "Crayon"
    hyp = "crayon it"
    r = M.dsr_normalize(ref)
    h = M.dsr_normalize(hyp)
    edits, n_chars, _ = M.cer_pair(r, h)
    wedits, n_words = M.wer_pair(r, h)
    return {
        "utt_id": "SPK_012_B2_CW50",
        "spk_anon": "SPK_012",
        "fold_id": "fold_03",
        "system": "B2",
        "seed": 42,
        "mic": 5,
        "ref_text": ref,
        "hyp_text": hyp,
        "ref_norm": r,
        "hyp_norm": h,
        "normalizer": M.NORMALIZER_VERSION,
        "n_ref_chars": n_chars,
        "n_ref_words": n_words,
        "edits_char": edits,
        "edits_word": wedits,
        "cer": edits / n_chars,
        "wer": wedits / n_words,
        "dur_s": 2.073,
    }


# ---------------------------------------------------------------------------
# Metric tests
# ---------------------------------------------------------------------------
def build_metric_suite(schema_path: Path | None) -> tuple:
    s = Suite("metric_unit_tests")
    derivations = []

    # ---- normaliser ------------------------------------------------------
    for raw, exp in [("A", "a"), ("an", "an"), ("the", "the"), ("Three", "three"),
                     ("0", "0"), ("OK", "ok"), ("crayon.", "crayon"), ("  Two  ", "two")]:
        s.check("normalizer", f"dsr_normalize({raw!r})", exp, M.dsr_normalize(raw))

    s.check("normalizer", "article 'a' is NOT deleted (must stay 'a')", "a", M.dsr_normalize("A"),
            note="Whisper-style article stripping would make the letter A unscorable")
    s.check("normalizer", "digit label is NOT expanded to a word", "0", M.dsr_normalize("0"),
            note="'0' must not become 'zero', or the digit and the word zero would collide")
    s.check("normalizer", "numeral vs word stay distinct", ("0" != "zero"),
            (M.dsr_normalize("0") != M.dsr_normalize("zero")))
    s.check("normalizer", "empty input -> empty output", "", M.dsr_normalize(""))
    s.check("normalizer", "None input -> empty output", "", M.dsr_normalize(None))

    # ---- CER -------------------------------------------------------------
    cases = [
        ("identical", "crayon", "crayon", 0, 6, 0.0),
        ("one substitution of three", "abc", "abd", 1, 3, 1 / 3),
        ("one deletion of four", "abcd", "abc", 1, 4, 1 / 4),
        ("one insertion over three", "abc", "abcd", 1, 3, 1 / 3),
        ("total replacement", "ab", "xy", 2, 2, 1.0),
        ("hypothesis empty (full deletion)", "abc", "", 3, 3, 1.0),
    ]
    for name, ref, hyp, exp_e, exp_n, exp_cer in cases:
        e, n, _ = M.cer_pair(ref, hyp)
        s.check("cer", f"{name}: edits", exp_e, e)
        s.check("cer", f"{name}: n_ref_chars", exp_n, n)
        s.check("cer", f"{name}: cer", exp_cer, (e / n) if n else None)
        derivations.append({
            "case": name, "ref": ref, "hyp": hyp,
            "hand_computation": f"edits={exp_e}, n_ref_chars={exp_n} -> CER={exp_e}/{exp_n}",
        })

    s.check("cer", "whitespace is ignored at character level", (0, 2), M.cer_pair("a b", "ab")[:2],
            note="documented convention: CER operates on non-whitespace characters")
    s.check("cer", "empty reference is not scorable", 0, M.cer_pair("", "xyz")[1],
            note="n_ref_chars == 0 -> the utterance is excluded, never scored as 0")

    # ---- micro vs macro aggregation -------------------------------------
    pairs = [(1, 1), (0, 9)]
    micro = M.corpus_cer(pairs)
    macro = sum(e / n for e, n in pairs) / len(pairs)
    s.check("cer", "corpus CER is micro-averaged", 0.1, micro,
            note="sum(edits)/sum(n_ref) = 1/10")
    s.check("cer", "macro average differs and is NOT used", True, abs(macro - 0.5) < 1e-12,
            note="macro would give (1.0 + 0.0)/2 = 0.5; the protocol mandates micro")
    derivations.append({
        "case": "micro_vs_macro", "per_utterance": pairs,
        "micro": "1/10 = 0.1 (pre-registered)",
        "macro": "(1/1 + 0/9)/2 = 0.5 (NOT used)",
    })

    # ---- WER -------------------------------------------------------------
    s.check("wer", "one substitution of three", (1, 3), M.wer_pair("a b c", "a b d"))
    s.check("wer", "one deletion of three", (1, 3), M.wer_pair("a b c", "a c"))
    s.check("wer", "one insertion over two", (1, 2), M.wer_pair("one two", "one two three"))
    s.check("wer", "identical", (0, 2), M.wer_pair("one two", "one two"))

    # ---- edit distance sanity -------------------------------------------
    s.check("edit_distance", "symmetric", M.edit_distance("abc", "abd"), M.edit_distance("abd", "abc"))
    s.check("edit_distance", "empty vs empty", 0, M.edit_distance("", ""))
    s.check("edit_distance", "empty vs nonempty", 5, M.edit_distance("", "abcde"))

    # ---- predictions schema ---------------------------------------------
    schema = None
    if schema_path and Path(schema_path).exists():
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        good = sample_prediction()
        problems = validate_record(good, schema)
        s.check("schema", "a conforming prediction record validates", [], problems)

        bad_mic = dict(good, mic=2)
        s.check("schema", "mic=2 is rejected (strict M5)", True,
                bool(validate_record(bad_mic, schema)))

        bad_norm = dict(good, normalizer="whisper")
        s.check("schema", "a foreign normalizer id is rejected", True,
                bool(validate_record(bad_norm, schema)))

        bad_utt = dict(good, utt_id="SPK_012_B2_B2_UW73")
        s.check("schema", "duplicated-block utt_id is rejected", True,
                bool(validate_record(bad_utt, schema)))

        bad_empty_ref = dict(good, ref_norm="")
        s.check("schema", "empty ref_norm is rejected", True,
                bool(validate_record(bad_empty_ref, schema)))

        missing = {k: v for k, v in good.items() if k != "edits_char"}
        s.check("schema", "a missing required field is rejected", True,
                bool(validate_record(missing, schema)))
    else:
        s.tests.append({"category": "schema", "name": "schema file present",
                        "expected": "exists", "actual": str(schema_path),
                        "passed": False, "note": "predictions_schema.json not found"})

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "suite_name": s.name,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "normalizer_version": M.NORMALIZER_VERSION,
            "preregistered_aggregation": "micro (sum of edits / sum of reference lengths)",
        },
        "metric_definitions": {
            "cer": "Levenshtein distance over non-whitespace characters / reference character count",
            "wer": "Levenshtein distance over whitespace tokens / reference token count",
            "corpus_cer": "sum(edits_char) / sum(n_ref_chars) — micro only",
            "corpus_wer": "sum(edits_word) / sum(n_ref_words) — micro only",
            "empty_reference_policy": "excluded from the denominator; never scored as 0",
            "normalizer_policy": "one function applied identically to ref_text and hyp_text",
        },
        "known_answer_derivations": derivations,
        **s.as_dict(),
    }
    return payload, s


# ---------------------------------------------------------------------------
# Bootstrap / permutation tests
# ---------------------------------------------------------------------------
def _per_speaker(n_speakers, ed_a, ed_b, n_ref):
    return {f"SPK_{i + 1:03d}": {"ed_a": ed_a, "ed_b": ed_b, "n_ref": n_ref}
            for i in range(n_speakers)}


def build_bootstrap_suite() -> tuple:
    s = Suite("bootstrap_unit_tests")

    # ---- bootstrap: all-zero differences -> p = 1.0 ----------------------
    res0 = M.paired_speaker_cluster_bootstrap(_per_speaker(15, 10, 10, 100), B=1000, seed=2000)
    s.check("bootstrap", "all-zero differences: obs_diff", 0.0, res0["obs_diff"])
    s.check("bootstrap", "all-zero differences: k == B", res0["n_bootstrap"], res0["p_value_k"])
    s.check("bootstrap", "all-zero differences: p == 1.0", 1.0, res0["p_value_plus_one"])
    s.check("bootstrap", "all-zero differences: CI is degenerate at 0",
            (0.0, 0.0), (res0["ci_low"], res0["ci_high"]))

    # ---- bootstrap: plus-one with k == 0 --------------------------------
    res1 = M.paired_speaker_cluster_bootstrap(_per_speaker(15, 100, 0, 100), B=200, seed=2000)
    s.check("bootstrap", "k=0 case: k", 0, res1["p_value_k"])
    s.check("bootstrap", "k=0 case: p fraction is 1/(B+1)", "1/201", res1["p_value_fraction"])
    s.check("bootstrap", "k=0 case: p value", 1 / 201, res1["p_value_plus_one"])
    s.check("bootstrap", "k=0 case: CI excludes zero", True, res1["ci_excludes_zero"])

    # ---- the mandated B=10000 formatting -------------------------------
    res2 = M.paired_speaker_cluster_bootstrap(_per_speaker(15, 100, 0, 100), B=10000, seed=2000)
    s.check("bootstrap", "B=10000,k=0: fraction", "1/10001", res2["p_value_fraction"])
    s.check("bootstrap", "B=10000,k=0: string form is 0.0000999900",
            "0.0000999900", res2["p_value_plus_one_str"],
            note="mandated plus-one form; never written as '< 0.0001'")
    s.check("bootstrap", "B=10000,k=0: p is not zero", True, res2["p_value_plus_one"] > 0.0)

    # ---- reproducibility ------------------------------------------------
    again = M.paired_speaker_cluster_bootstrap(_per_speaker(15, 100, 0, 100), B=10000, seed=2000)
    s.check("bootstrap", "same seed reproduces the same CI",
            (res2["ci_low"], res2["ci_high"]), (again["ci_low"], again["ci_high"]))

    # heterogeneous speakers are required for the resampling width to be non-zero;
    # with identical speakers every replicate is identical and the CI is degenerate.
    hetero = {f"SPK_{i + 1:03d}": {"ed_a": 5 + 3 * (i % 7), "ed_b": 2 + 2 * (i % 5), "n_ref": 100}
              for i in range(15)}
    rh = M.paired_speaker_cluster_bootstrap(hetero, B=10000, seed=2000)
    s.check("bootstrap", "heterogeneous speakers: CI has positive width", True,
            rh["ci_high"] > rh["ci_low"],
            note="confirms the interval is a resampling interval, not a closed form")
    s.check("bootstrap", "heterogeneous speakers: seed is recorded", 2000, rh["seed"])

    # ---- closed-form sanity: single speaker, exact numbers --------------
    one = M.paired_speaker_cluster_bootstrap({"SPK_001": {"ed_a": 3, "ed_b": 1, "n_ref": 10}},
                                             B=100, seed=1)
    s.check("bootstrap", "one speaker: cer_a", 0.3, one["cer_a"])
    s.check("bootstrap", "one speaker: cer_b", 0.1, one["cer_b"])
    s.check("bootstrap", "one speaker: diff", 0.2, one["obs_diff"])

    # ---- exact permutation: all-zero -> p = 1.0 -------------------------
    z = {f"SPK_{i + 1:03d}": 0.0 for i in range(15)}
    pz = M.exact_sign_flip_permutation(z)
    s.check("permutation", "all-zero: n_permutations == 2**15", 32768, pz["n_permutations"])
    s.check("permutation", "all-zero: p == 1.0", 1.0, pz["p_value_exact_two_sided"])
    s.check("permutation", "all-zero: every sign vector is extreme", 32768, pz["count_extreme"])

    # ---- exact permutation: 15 identical non-zero diffs -> 2/32768 ------
    same = {f"SPK_{i + 1:03d}": 0.1 for i in range(15)}
    ps = M.exact_sign_flip_permutation(same)
    expected_p = 2 / 32768
    s.check("permutation", "all-same-sign (N=15): count_extreme == 2", 2, ps["count_extreme"])
    s.check("permutation", "all-same-sign (N=15): p == 2/32768", expected_p,
            ps["p_value_exact_two_sided"], tol=1e-15)
    s.check("permutation", "all-same-sign (N=15): p as decimal",
            "0.00006103515625", f"{expected_p:.14f}")

    # ---- exact permutation: sign flip symmetry -------------------------
    flip = {k: -v for k, v in same.items()}
    pf = M.exact_sign_flip_permutation(flip)
    s.check("permutation", "p is invariant under global sign flip",
            ps["p_value_exact_two_sided"], pf["p_value_exact_two_sided"])

    # ---- exact permutation: a weak effect must not be significant ------
    weak = {f"SPK_{i + 1:03d}": (0.01 if i < 8 else -0.01) for i in range(15)}
    pw = M.exact_sign_flip_permutation(weak)
    s.check("permutation", "balanced signs: p is large", True, pw["p_value_exact_two_sided"] > 0.5)
    s.check("permutation", "p is always a multiple of 1/2**N", True,
            abs(pw["p_value_exact_two_sided"] * 32768 - round(pw["p_value_exact_two_sided"] * 32768)) < 1e-9)

    # ---- guards ----------------------------------------------------------
    s.raises("permutation", "more than 20 speakers is refused",
             ValueError, lambda: M.exact_sign_flip_permutation({f"S{i}": 0.1 for i in range(21)}))
    s.raises("bootstrap", "empty input is refused",
             ValueError, lambda: M.paired_speaker_cluster_bootstrap({}))

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "suite_name": s.name,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "reporting_policy": {
            "primary": "paired speaker-cluster bootstrap: mean CER difference + 95% percentile CI",
            "bootstrap_p_value": "optional; if reported it MUST use p = (k + 1) / (B + 1)",
            "exact_permutation": "reported in its own column; never merged with the bootstrap CI",
            "prohibited": [
                "writing 'p < 0.0001' for a zero extreme count",
                "interpreting a bootstrap CI as a hypothesis test p-value",
                "substituting a macro average for the micro corpus CER",
            ],
            "separation_note": ("The 95% CI answers 'how large is the difference'; the "
                                "permutation p answers 'is there any effect at all'. "
                                "They are different questions and are reported side by side, "
                                "never collapsed into one claim."),
        },
        "design": {
            "bootstrap_unit": "speaker (cluster), resampled with replacement, B=10000",
            "bootstrap_seed": 2000,
            "permutation_unit": "patient-level paired difference, full 2**N enumeration",
            "n_patients": 15,
            "n_permutations": 32768,
        },
        **s.as_dict(),
    }
    return payload, s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP001 Gate A unit tests")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--schema", default=None,
                    help="path to predictions_schema.json")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metric_payload, metric_suite = build_metric_suite(
        Path(args.schema) if args.schema else None)
    boot_payload, boot_suite = build_bootstrap_suite()

    (out / "metric_unit_tests.json").write_text(
        json.dumps(metric_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "bootstrap_unit_tests.json").write_text(
        json.dumps(boot_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "metric_unit_tests": f"{metric_suite.n_passed}/{len(metric_suite.tests)}",
        "bootstrap_unit_tests": f"{boot_suite.n_passed}/{len(boot_suite.tests)}",
        "all_passed": metric_suite.n_passed == len(metric_suite.tests)
                      and boot_suite.n_passed == len(boot_suite.tests),
        "failures": [t["name"] for t in (metric_suite.tests + boot_suite.tests) if not t["passed"]],
    }, indent=2))
    return 0 if (metric_suite.n_passed == len(metric_suite.tests)
                 and boot_suite.n_passed == len(boot_suite.tests)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
