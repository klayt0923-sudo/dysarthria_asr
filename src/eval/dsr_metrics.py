"""Text normalisation, CER/WER and the two inference procedures used by EXP001.

Design constraints (see docs/RESEARCH_PROTOCOL.md and EXP001_SPEC.md):

* **Pure CPU / pure numpy.** This module must never import torch.
* **One normaliser for both sides.** ``ref_text`` and ``hyp_text`` are always
  passed through the *same* function, selected once by
  ``experiments/exp_001_baseline/normalizer_collision_audit.json``.
* **Inference is pre-registered.** The primary report is a paired
  speaker-cluster bootstrap *mean difference with a 95 % CI*.  A bootstrap
  p-value is optional and, when reported, MUST use the plus-one correction
  ``p = (k + 1) / (B + 1)``.  The exact paired sign-flip permutation test over
  the 15 patients is reported in its own column and is never mixed with the CI.

Naming of the two normalisers
-----------------------------
``whisper_normalize``
    The reference oracle from ``openai-whisper`` (``EnglishTextNormalizer``).
    Only used by the collision audit; it is an *external dependency* and is
    therefore imported lazily.
``dsr_normalize``
    The task-specific deterministic normaliser: NFKC -> lowercase -> punctuation
    to space -> whitespace collapse.  It deliberately keeps the lexically
    meaningful articles ``a / an / the`` and the original letter / digit /
    abbreviation semantics; it never expands numbers or deletes stop words.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "dsr_normalize",
    "whisper_normalize",
    "available_normalizers",
    "edit_distance",
    "cer_pair",
    "wer_pair",
    "corpus_cer",
    "paired_speaker_cluster_bootstrap",
    "exact_sign_flip_permutation",
    "NORMALIZER_VERSION",
]

NORMALIZER_VERSION = "dsr-norm-v1"

# ---------------------------------------------------------------------------
# Normalisers
# ---------------------------------------------------------------------------
# Anything that is not a letter / digit / whitespace becomes a space; this keeps
# word boundaries intact instead of gluing tokens together ("a-b" -> "a b").
_NON_WORD_RE = re.compile(r"[^0-9a-z\s]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def dsr_normalize(text: Optional[str]) -> str:
    """Task-specific deterministic normaliser (``dsr-norm-v1``).

    Steps: Unicode NFKC -> lowercase -> punctuation to space -> whitespace collapse.

    It intentionally does **not**:

    * delete articles (``a`` / ``an`` / ``the`` are the letters and words that
      a dysarthric speaker is actually asked to produce),
    * expand numbers or abbreviations (``0`` must stay ``0``, not ``zero``),
    * spell out single letters.

    Guarantees on the 449-label UASpeech vocabulary: 0 empty outputs, 0 collisions
    (verified by ``experiments/exp_001_baseline/normalizer_collision_audit.json``).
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

    Imported lazily so that this module stays dependency-free for training code.
    Raises ``RuntimeError`` when the optional dependency is unavailable.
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
                "(see EXP001_SPEC.md) before running the normalizer collision audit. "
                f"Original error: {_WHISPER_IMPORT_ERROR}"
            ) from exc
    return _WHISPER_NORM("" if text is None else str(text))


def available_normalizers() -> Dict[str, bool]:
    """Report which normalisers can actually run in this interpreter."""
    out = {"dsr_normalize": True}
    try:
        whisper_normalize("probe")
        out["whisper_normalize"] = True
    except RuntimeError:
        out["whisper_normalize"] = False
    return out


# ---------------------------------------------------------------------------
# Edit distance / CER / WER
# ---------------------------------------------------------------------------
def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance between two token sequences (unit cost).

    Iterative two-row DP so that a single call is O(len(ref) * len(hyp)) time and
    O(min(len)) memory.
    """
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
            cur[j] = min(prev[j] + 1,        # deletion
                         cur[j - 1] + 1,     # insertion
                         prev[j - 1] + cost)  # substitution
        prev = cur
    return prev[h]


def _chars(s: str) -> List[str]:
    """Character sequence with runs of whitespace collapsed to one token."""
    return [c for c in s if not c.isspace()]


def _words(s: str) -> List[str]:
    return s.split()


def cer_pair(ref_norm: str, hyp_norm: str) -> Tuple[int, int, int]:
    """Return ``(edits, n_ref_chars, cer_numerator)`` for one utterance.

    ``n_ref_chars`` is the CER denominator.  When it is 0 the utterance carries no
    scorable reference and callers must exclude it from the corpus CER.
    """
    r = _chars(ref_norm or "")
    h = _chars(hyp_norm or "")
    return edit_distance(r, h), len(r), 0


def wer_pair(ref_norm: str, hyp_norm: str) -> Tuple[int, int]:
    """Return ``(edits, n_ref_words)`` for one utterance."""
    r = _words(ref_norm or "")
    h = _words(hyp_norm or "")
    return edit_distance(r, h), len(r)


def corpus_cer(pairs: Iterable[Tuple[int, int]]) -> float:
    """Micro-averaged CER = sum(edits) / sum(ref_chars).

    ``pairs`` is an iterable of ``(edits, n_ref)``.  Micro-averaging is the
    pre-registered aggregation; macro (per-utterance mean) is never substituted.
    """
    total_e = 0
    total_n = 0
    for e, n in pairs:
        total_e += int(e)
        total_n += int(n)
    if total_n == 0:
        return float("nan")
    return total_e / total_n


# ---------------------------------------------------------------------------
# Inference 1: paired speaker-cluster bootstrap
# ---------------------------------------------------------------------------
BOOTSTRAP_EXACT_NOTE = (
    "Primary report is the mean difference and its 95% percentile CI. Any "
    "bootstrap p-value uses the plus-one correction p=(k+1)/(B+1); a zero "
    "empirical count is therefore reported as 1/(B+1) (e.g. 0.00009999 for "
    "B=10000), never as 'p < 0.0001'."
)


def paired_speaker_cluster_bootstrap(
    per_speaker: Dict[str, Dict[str, float]],
    B: int = 10000,
    seed: int = 2000,
    ci: float = 0.95,
) -> dict:
    """Paired cluster bootstrap over *speakers* (the independent unit).

    ``per_speaker[spk]`` must contain ``ed_a``, ``ed_b`` and ``n_ref``: the edit
    counts of systems A and B on that speaker's utterances plus the total number
    of reference characters (the CER denominator).  Resampling speakers with
    replacement preserves the within-speaker correlation that a naive
    utterance-level bootstrap would ignore.

    Returns the observed difference, the CI and — separately — a plus-one
    corrected two-sided p-value.  The CI and the p-value answer different
    questions and must be reported in separate columns.
    """
    keys = sorted(per_speaker)
    if not keys:
        raise ValueError("per_speaker is empty")
    ed_a = np.array([per_speaker[k]["ed_a"] for k in keys], dtype=np.float64)
    ed_b = np.array([per_speaker[k]["ed_b"] for k in keys], dtype=np.float64)
    nref = np.array([per_speaker[k]["n_ref"] for k in keys], dtype=np.float64)
    if np.any(nref <= 0):
        raise ValueError("every speaker needs n_ref > 0")

    def _diff(mask_idx) -> np.ndarray:
        na = nref[mask_idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return ed_a[mask_idx].sum(axis=1) / na - ed_b[mask_idx].sum(axis=1) / na

    obs_a = ed_a.sum() / nref.sum()
    obs_b = ed_b.sum() / nref.sum()
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    boot = _diff(idx)

    lo_q, hi_q = (1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0
    lo, hi = np.percentile(boot, [lo_q * 100.0, hi_q * 100.0])

    # Plus-one corrected p-value. The mandate fixes the form p = (k + 1) / (B + 1)
    # where k counts the replicates that contradict the observed direction. It is
    # deliberately NOT doubled: a directional bootstrap p-value and a percentile CI
    # answer different questions and are reported in separate fields.
    if obs_diff > 0:
        k = int(np.count_nonzero(boot <= 0.0))
    elif obs_diff < 0:
        k = int(np.count_nonzero(boot >= 0.0))
    else:
        k = B
    p_one = (k + 1) / (B + 1)

    return {
        "n_speakers": int(len(keys)),
        "n_bootstrap": int(B),
        "seed": int(seed),
        "cer_a": round(float(obs_a), 6),
        "cer_b": round(float(obs_b), 6),
        "obs_diff": round(float(obs_diff), 6),
        "ci_level": ci,
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "ci_method": f"percentile bootstrap over speakers, {(1 - ci) / 2:.4f} / {(1 + ci) / 2:.4f} quantiles",
        "p_value_plus_one": float(p_one),
        "p_value_plus_one_str": f"{p_one:.10f}",
        "p_value_fraction": f"{k + 1}/{B + 1}",
        "p_value_k": int(k),
        "p_value_direction": "directional (replicates contradicting the observed sign)",
        "p_value_formula": "p = (k + 1) / (B + 1)",
        "note": BOOTSTRAP_EXACT_NOTE,
    }


# ---------------------------------------------------------------------------
# Inference 2: exact paired sign-flip permutation test
# ---------------------------------------------------------------------------
MAX_EXACT_N = 20


def exact_sign_flip_permutation(
    per_speaker_diffs: Dict[str, float],
    tol: float = 1e-12,
) -> dict:
    """Exact two-sided paired sign-flip permutation test (full enumeration).

    With ``N`` patients this enumerates all ``2**N`` sign vectors and computes

        p = #{ s : |mean(s_i * d_i)| >= |mean(d_i)| } / 2**N

    Because the enumeration is exhaustive the result is *exact* (no Monte Carlo
    error) and reproduces the classical sign-flip test for a paired design with
    speaker-level clustering.

    Reference values used as unit tests:

    * all ``d_i == 0``  -> ``p = 1.0``
    * all ``d_i == c != 0`` (N = 15) -> ``p = 2 / 32768 = 0.00006103515625``
    """
    keys = sorted(per_speaker_diffs)
    d = np.array([float(per_speaker_diffs[k]) for k in keys], dtype=np.float64)
    n = len(d)
    if n == 0:
        raise ValueError("no speaker differences supplied")
    if n > MAX_EXACT_N:
        raise ValueError(
            f"exact enumeration needs n <= {MAX_EXACT_N} (got {n}); "
            f"2**{n} sign vectors is too large"
        )

    obs = float(np.mean(d))
    n_perm = 2 ** n

    if np.allclose(d, 0.0):
        return {
            "n_speakers": int(n),
            "n_permutations": int(n_perm),
            "observed_mean_diff": 0.0,
            "p_value_exact_two_sided": 1.0,
            "count_extreme": int(n_perm),
            "test": "exact paired sign-flip permutation (two-sided)",
        }

    idx = np.arange(n_perm, dtype=np.int64)
    signs = (((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1) * 2 - 1).astype(np.int8)
    stats = (signs.astype(np.float64) @ d) / n
    count = int(np.count_nonzero(np.abs(stats) >= abs(obs) - tol))
    p = count / n_perm

    return {
        "n_speakers": int(n),
        "n_permutations": int(n_perm),
        "observed_mean_diff": round(obs, 8),
        "p_value_exact_two_sided": float(f"{p:.10g}"),
        "p_value_fraction": f"{count}/{n_perm}",
        "count_extreme": count,
        "test": "exact paired sign-flip permutation (two-sided)",
        "definition": "p = #{s in {-1,+1}^N : |mean(s_i d_i)| >= |mean(d_i)|} / 2^N",
    }
