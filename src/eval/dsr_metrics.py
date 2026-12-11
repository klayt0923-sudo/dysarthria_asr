"""Text normalisation, error-rate estimators and the two inference procedures.

Design contract (v1.1)
----------------------
* **Pure CPU / pure numpy.**  This module must never import torch.
* **One normaliser for both sides.**  ``ref_text`` and ``hyp_text`` always pass
  through the *same* function, selected once by
  ``experiments/exp_001_baseline/normalizer_collision_audit.json``.
* **One estimator, used everywhere.**  The primary endpoint is **Macro Speaker
  WER**: compute the error rate per test speaker, then take the arithmetic mean
  over speakers.  Secondary is **Macro Speaker CER**.  *Pooled* (corpus-level)
  rates are reported separately as a literature-alignment extra and are never
  substituted for the macro endpoint.
* **Bootstrap and permutation act on the same vector.**  Both consume the same
  ``{speaker: paired_difference}`` mapping of the macro endpoint, so the point
  estimate, the confidence interval and the exact p-value all describe one
  identical quantity.
* **No bootstrap p-value.**  A percentile bootstrap yields an interval, not a
  test.  A significance statement comes only from
  :func:`exact_sign_flip_permutation`.

Normaliser ``dsr-norm-v1.1``
----------------------------
Unicode NFKC -> lowercase -> punctuation (including hyphens) to space ->
whitespace collapse.  Hyphens therefore become spaces *by design*:
``"X-ray"`` normalises to ``"x ray"``, so a model that emits ``"x ray"`` is not
punished for dropping the hyphen.  Articles (``a / an / the``), digit words and
abbreviations are never deleted or expanded.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "NORMALIZER_VERSION",
    "LEXICON_SIZES",
    "dsr_normalize",
    "whisper_normalize",
    "available_normalizers",
    "edit_distance",
    "cer_counts",
    "wer_counts",
    "aggregate_by_speaker",
    "speaker_rates",
    "macro_mean",
    "pooled_rate",
    "paired_speaker_diffs",
    "paired_bootstrap_ci",
    "exact_sign_flip_permutation",
    "directional_one_sided_bootstrap_p",
    "closed_lexicon_word_accuracy",
]

# v1.1: hyphen handling is now an explicit, documented part of the contract.
NORMALIZER_VERSION = "dsr-norm-v1.1"

# ---------------------------------------------------------------------------
# Normalisers
# ---------------------------------------------------------------------------
# Anything that is not a letter / digit / whitespace becomes a space, so word
# boundaries survive instead of tokens being glued together ("X-ray" -> "x ray").
_NON_WORD_RE = re.compile(r"[^0-9a-z\s]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def dsr_normalize(text: Optional[str]) -> str:
    """Task-specific deterministic normaliser (``dsr-norm-v1.1``).

    Steps: NFKC -> lowercase -> punctuation (incl. hyphen) to space -> collapse.

    It intentionally does **not** delete articles, expand number words, expand
    abbreviations, spell out letters, or rewrite spelling variants.  Verified on
    the 449-label UASpeech vocabulary: 0 empty outputs, 0 collisions.
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.lower()
    s = _NON_WORD_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


_WHISPER_NORM = None
_WHISPER_IMPORT_ERROR: Optional[str] = None


def whisper_normalize(text: Optional[str]) -> str:
    """Reference oracle: ``openai_whisper.normalizers.EnglishTextNormalizer``.

    Only used by the collision audit.  Imported lazily so training code stays
    dependency-free.  Raises ``RuntimeError`` when the package is unavailable.
    """
    global _WHISPER_NORM, _WHISPER_IMPORT_ERROR
    if _WHISPER_NORM is None:
        try:
            from whisper.normalizers import EnglishTextNormalizer  # type: ignore

            _WHISPER_NORM = EnglishTextNormalizer()
            _WHISPER_IMPORT_ERROR = None
        except Exception as exc:  # noqa: BLE001
            _WHISPER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(
                "openai-whisper is not importable; install it in an isolated env "
                "(see EXP001_SPEC_v1.1.md) before running the normalizer audit. "
                f"Original error: {_WHISPER_IMPORT_ERROR}"
            ) from exc
    return _WHISPER_NORM("" if text is None else str(text))


def available_normalizers() -> Dict[str, bool]:
    out = {"dsr_normalize": True}
    try:
        whisper_normalize("probe")
        out["whisper_normalize"] = True
    except RuntimeError:
        out["whisper_normalize"] = False
    return out


# ---------------------------------------------------------------------------
# Edit distance and per-utterance counts
# ---------------------------------------------------------------------------
def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Unit-cost Levenshtein distance, two-row DP."""
    r, h = len(ref), len(hyp)
    if r == 0:
        return h
    if h == 0:
        return r
    prev = list(range(h + 1))
    for i in range(1, r + 1):
        cur = [i] + [0] * h
        ri = ref[i - 1]
        for j in range(1, h + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[h]


def _chars(s: str) -> List[str]:
    """Non-whitespace characters (CER operates on characters, not spaces)."""
    return [c for c in s if not c.isspace()]


def _words(s: str) -> List[str]:
    return (s or "").split()


def cer_counts(ref_norm: str, hyp_norm: str) -> Tuple[int, int]:
    """Return ``(edits, n_ref_chars)`` for one utterance."""
    r = _chars(ref_norm or "")
    h = _chars(hyp_norm or "")
    return edit_distance(r, h), len(r)


def wer_counts(ref_norm: str, hyp_norm: str) -> Tuple[int, int]:
    """Return ``(edits, n_ref_words)`` for one utterance."""
    r = _words(ref_norm)
    h = _words(hyp_norm)
    return edit_distance(r, h), len(r)


# ---------------------------------------------------------------------------
# Speaker-level aggregation and the two aggregation rules
# ---------------------------------------------------------------------------
def aggregate_by_speaker(rows: Iterable[dict], kind: str = "char") -> Dict[str, dict]:
    """Sum errors and references per speaker.

    ``rows`` must expose ``spk_anon`` plus ``edits_char``/``n_ref_chars``
    (``kind="char"``) or ``edits_word``/``n_ref_words`` (``kind="word"``).

    Utterances with zero references are skipped: they carry no denominator and
    must never be scored as 0.
    """
    e_key = f"edits_{kind}" if kind in ("char", "word") else f"edits_{kind}"
    n_key = f"n_ref_{'chars' if kind == 'char' else 'words'}"
    agg: Dict[str, dict] = {}
    for row in rows:
        spk = row.get("spk_anon")
        if spk is None:
            continue
        n = int(row.get(n_key) or 0)
        if n <= 0:
            continue
        e = int(row.get(e_key) or 0)
        slot = agg.setdefault(spk, {"errors": 0, "refs": 0})
        slot["errors"] += e
        slot["refs"] += n
    return agg


def speaker_rates(agg: Dict[str, dict]) -> Dict[str, float]:
    """Per-speaker error rate (errors / refs within that speaker)."""
    return {spk: (v["errors"] / v["refs"]) for spk, v in agg.items() if v["refs"] > 0}


def macro_mean(rates: Dict[str, float]) -> float:
    """Unweighted arithmetic mean over speakers — **the primary aggregation**."""
    if not rates:
        return float("nan")
    return float(np.mean(list(rates.values())))


def pooled_rate(agg: Dict[str, dict]) -> float:
    """Corpus-level rate = sum(errors) / sum(refs) — literature alignment only."""
    e = sum(v["errors"] for v in agg.values())
    n = sum(v["refs"] for v in agg.values())
    return e / n if n else float("nan")


def paired_speaker_diffs(agg_a: Dict[str, dict], agg_b: Dict[str, dict],
                         speakers: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Per-speaker paired difference of the *same* estimator (A minus B).

    This single mapping feeds both the bootstrap and the permutation test, which
    is what makes the interval and the p-value statements about one quantity.
    Only speakers present in both systems are used.
    """
    ra = speaker_rates(agg_a)
    rb = speaker_rates(agg_b)
    keys = sorted(set(ra) & set(rb)) if speakers is None else list(speakers)
    back = [k for k in keys if k in ra and k in rb]
    return {k: ra[k] - rb[k] for k in back}


# ---------------------------------------------------------------------------
# Inference 1: paired bootstrap CI over speakers (no p-value)
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(diffs: Dict[str, float], B: int = 10000, seed: int = 2000,
                        ci: float = 0.95) -> dict:
    """Percentile bootstrap over speakers of the **mean paired difference**.

    The resampling unit is the speaker because utterances inside a speaker are
    not independent.  The interval answers *how large* the difference is; it is
    explicitly **not** a hypothesis test and this function returns no p-value.
    """
    keys = sorted(diffs)
    if not keys:
        raise ValueError("no speaker differences supplied")
    d = np.array([diffs[k] for k in keys], dtype=np.float64)
    obs = float(d.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boot = d[idx].mean(axis=1)

    lo_q = (1.0 - ci) / 2.0
    hi_q = 1.0 - lo_q
    lo, hi = np.percentile(boot, [lo_q * 100.0, hi_q * 100.0])

    return {
        "estimator": "macro speaker mean paired difference",
        "n_speakers": len(keys),
        "n_bootstrap": int(B),
        "seed": int(seed),
        "observed_mean_diff": round(obs, 8),
        "ci_level": ci,
        "ci_low": round(float(lo), 8),
        "ci_high": round(float(hi), 8),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "bootstrap_mean_of_replicates": round(float(boot.mean()), 8),
        "p_value": None,
        "p_value_note": ("removed by design: a percentile bootstrap gives an interval, "
                         "not an exact test. Use exact_sign_flip_permutation() for p."),
    }


# ---------------------------------------------------------------------------
# Inference 2: exact paired sign-flip permutation
# ---------------------------------------------------------------------------
MAX_EXACT_N = 20


def exact_sign_flip_permutation(diffs: Dict[str, float], tol: float = 1e-12) -> dict:
    """Exact two-sided paired sign-flip test over all ``2**N`` sign vectors.

    Statistic: ``mean(d)``.  ``p = #{s : |mean(s_i d_i)| >= |mean(d_i)|} / 2**N``.

    With the 15 test patients this is a full enumeration of 32,768 sign vectors,
    so the p-value is exact (no Monte-Carlo error).  Known reference values:
    all-zero differences -> 1.0; 15 identical non-zero differences -> 2/32768.
    """
    keys = sorted(diffs)
    d = np.array([float(diffs[k]) for k in keys], dtype=np.float64)
    n = len(d)
    if n == 0:
        raise ValueError("no speaker differences supplied")
    if n > MAX_EXACT_N:
        raise ValueError(f"exact enumeration needs n <= {MAX_EXACT_N} (got {n})")

    n_perm = 2 ** n
    obs = float(d.mean())

    if np.allclose(d, 0.0):
        return {
            "estimator": "macro speaker mean paired difference",
            "test": "exact paired sign-flip permutation (two-sided)",
            "n_speakers": n, "n_permutations": n_perm,
            "observed_mean_diff": 0.0,
            "count_extreme": int(n_perm),
            "p_value_exact_two_sided": 1.0,
            "p_value_fraction": f"{n_perm}/{n_perm}",
        }

    idx = np.arange(n_perm, dtype=np.int64)
    signs = (((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1) * 2 - 1).astype(np.float64)
    stats = (signs @ d) / n
    count = int(np.count_nonzero(np.abs(stats) >= abs(obs) - tol))

    return {
        "estimator": "macro speaker mean paired difference",
        "test": "exact paired sign-flip permutation (two-sided)",
        "n_speakers": n, "n_permutations": n_perm,
        "observed_mean_diff": round(obs, 8),
        "count_extreme": count,
        "p_value_exact_two_sided": float(f"{count / n_perm:.10g}"),
        "p_value_fraction": f"{count}/{n_perm}",
        "definition": "p = #{s in {-1,+1}^N : |mean(s_i d_i)| >= |mean(d_i)|} / 2^N",
    }


def directional_one_sided_bootstrap_p(diffs: Dict[str, float], B: int = 10000,
                                      seed: int = 2000) -> dict:
    """Optional plus-one bootstrap p-value, **directional and one-sided only**.

    Kept out of the default report because it is not interchangeable with a
    two-sided exact test and is easily misread.  When used, the plus-one form
    ``p = (k + 1) / (B + 1)`` is applied and a zero count is reported as
    ``1/(B+1)`` — never as ``p < 0.0001``.
    """
    keys = sorted(diffs)
    if not keys:
        raise ValueError("no speaker differences supplied")
    d = np.array([diffs[k] for k in keys], dtype=np.float64)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)

    if obs > 0:
        k = int(np.count_nonzero(boot <= 0.0))
    elif obs < 0:
        k = int(np.count_nonzero(boot >= 0.0))
    else:
        k = B
    p = (k + 1) / (B + 1)
    return {
        "kind": "directional_one_sided_bootstrap_p",
        "warning": "one-sided, not a substitute for the exact two-sided permutation test",
        "observed_mean_diff": round(obs, 8),
        "n_bootstrap": int(B), "seed": int(seed), "k": k,
        "p_value_plus_one": float(p),
        "p_value_plus_one_str": f"{p:.10f}",
        "p_value_fraction": f"{k + 1}/{B + 1}",
    }


# ---------------------------------------------------------------------------
# Closed-lexicon diagnostic
# ---------------------------------------------------------------------------
# The two protocols constrain the decoder with DIFFERENT vocabularies and must
# never be mixed.  A canonical-155 number is not comparable to a full-449 number.
LEXICON_SIZES = {
    "uaspeech_full_449": 449,        # 15-fold LOSO main protocol
    "uaspeech_canonical_155": 155,   # Block-2 CTEST literature-aligned protocol
}


def closed_lexicon_word_accuracy(rows: Iterable[dict], lexicon_id: str,
                                 allowed: Iterable[str], strict: bool = True) -> dict:
    """Word accuracy of the constrained decode against a *named* lexicon.

    ``lexicon_id`` is mandatory because the two protocols use different
    vocabularies (449 full forms vs the 155 canonical prompts).  Both the
    reference and the constrained hypothesis must lie inside the declared lexicon;
    anything outside it is a protocol violation, not a model error.

    ``strict=True`` raises ``ValueError`` on the first violation (the default:
    silently scoring an out-of-lexicon row would corrupt the diagnostic).
    ``strict=False`` counts them in ``n_out_of_lexicon`` and treats them as misses.
    """
    if lexicon_id not in LEXICON_SIZES:
        raise ValueError(f"unknown lexicon_id {lexicon_id!r}; "
                         f"expected one of {sorted(LEXICON_SIZES)}")
    allowed_norm = {dsr_normalize(w) for w in allowed if w}
    if not allowed_norm:
        raise ValueError("allowed lexicon is empty")

    expected = LEXICON_SIZES[lexicon_id]
    size_ok = len(allowed_norm) == expected

    total = hits = 0
    out_of_lexicon = []
    ref_out_of_lexicon = []

    for row in rows:
        ref = (row.get("ref_norm") or "").strip()
        if not ref:
            continue
        hyp = (row.get("hyp_closed_norm") or "").strip()
        if ref not in allowed_norm:
            ref_out_of_lexicon.append({"ref_norm": ref, "utt_id": row.get("utt_id")})
        if hyp and hyp not in allowed_norm:
            out_of_lexicon.append({"hyp_closed_norm": hyp, "utt_id": row.get("utt_id")})
        total += 1
        if hyp == ref:
            hits += 1

    violations = len(out_of_lexicon) + len(ref_out_of_lexicon)
    if strict and violations:
        raise ValueError(
            f"{violations} row(s) fall outside lexicon {lexicon_id!r} "
            f"({len(out_of_lexicon)} hypothesis, {len(ref_out_of_lexicon)} reference); "
            f"first: { (out_of_lexicon or ref_out_of_lexicon)[:3] }")

    return {
        "lexicon_id": lexicon_id,
        "lexicon_expected_size": expected,
        "lexicon_actual_size": len(allowed_norm),
        "lexicon_size_matches_protocol": size_ok,
        "n_scored": total,
        "n_exact": hits,
        "accuracy": (hits / total) if total else float("nan"),
        "n_out_of_lexicon": len(out_of_lexicon),
        "n_ref_out_of_lexicon": len(ref_out_of_lexicon),
        "strict": strict,
        "definition": ("constrained decode equals the normalised reference exactly, "
                       "with ref and hyp both confined to the declared lexicon"),
    }
