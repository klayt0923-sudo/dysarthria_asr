"""Normalizer collision audit for the 449-label UASpeech vocabulary.

Why this exists
---------------
EXP001 scores isolated words.  If the normaliser maps two *distinct* reference
labels onto the same string, two different words become indistinguishable and the
CER is silently deflated.  If it maps a label to the empty string, that
utterance's denominator vanishes.  Neither failure is visible in an aggregate
number, so it has to be audited before the metric is frozen.

This script compares, over every raw UASpeech label:

* ``whisper_normalize`` — ``openai-whisper``'s ``EnglishTextNormalizer`` (oracle),
* ``dsr_normalize``    — the task-specific deterministic normaliser (``dsr-norm-v1``),

and reports per normaliser: the full label mapping, empty outputs, many-to-one
collisions, and focused checks for letters, digits, abbreviations and command
words.

Output: ``experiments/exp_001_baseline/normalizer_collision_audit.json``.
Run with an interpreter that has ``openai-whisper`` installed (see EXP001_SPEC.md).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..eval.dsr_metrics import (
    NORMALIZER_VERSION,
    available_normalizers,
    dsr_normalize,
    whisper_normalize,
)
from .uaspeech_meta import load_word_table, prompt_kind

# Codes that are letters / digits / command words in the UASpeech scheme.
KIND_OF_CODE = {
    "L": "letter",
    "D": "digit",
    "C": "command_word",
    "CW": "common_word",
    "UW": "uncommon_word",
}


def code_kind(code: str) -> str:
    c = code.upper()
    if c.startswith("UW") or "_UW" in c:
        return "uncommon_word"
    if c.startswith("CW"):
        return "common_word"
    if c.startswith("D") and c[1:].isdigit():
        return "digit"
    if c.startswith("L") and len(c) == 2:
        return "letter"
    if c.startswith("C") and c[1:].isdigit():
        return "command_word"
    return "other"


def _is_abbreviation(label: str) -> bool:
    """All-caps multi-character label, or one containing a period."""
    return ("." in label) or (len(label) > 1 and label.isupper())


def _collisions(pairs) -> dict:
    """Group ``(raw, normalized)`` pairs by normalized form where >1 raw maps in."""
    by_norm: dict[str, list] = defaultdict(list)
    for raw, norm in pairs:
        by_norm[norm].append(raw)
    groups = {k: sorted(v) for k, v in by_norm.items() if len(v) > 1}
    return {
        "n_collision_groups": len(groups),
        "n_labels_affected": sum(len(v) for v in groups.values()),
        "groups": dict(sorted(groups.items())),
    }


def _empty_check(pairs) -> dict:
    empties = sorted(raw for raw, norm in pairs if norm == "")
    return {"n_empty": len(empties), "labels": empties}


def _category_report(labels, pairs_map, kind_filter) -> dict:
    sub = [(lbl, pairs_map[lbl]) for lbl in labels if kind_filter(lbl)]
    if not sub:
        return {"n_labels": 0}
    norms = [n for _l, n in sub]
    dupe = len(norms) - len(set(norms))
    return {
        "n_labels": len(sub),
        "n_empty": sum(1 for n in norms if n == ""),
        "n_intra_category_collisions": dupe,
        "collision_groups": _collisions(sub)["groups"],
        "samples": [{"raw": l, "normalized": n} for l, n in sub[:8]],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Normalizer collision audit")
    ap.add_argument("--data-root", default=os.environ.get("DSR_DATA_ROOT", "datasets/UASpeech"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    word_tbl = load_word_table(Path(args.data_root) / "doc/speaker_wordlist.xls")

    # distinct raw labels -> the codes that produce them
    codes_of: dict[str, list] = defaultdict(list)
    for code, raw in word_tbl.items():
        codes_of[raw].append(code)
    labels = sorted(codes_of)

    kinds_of: dict[str, list] = {}
    for raw, codes in codes_of.items():
        kinds_of[raw] = sorted({code_kind(c) for c in codes})

    # ---- run both normalisers over every label -----------------------------
    avail = available_normalizers()
    whisper_ver = None
    try:
        whisper_ver = md.version("openai-whisper")
    except Exception:  # noqa: BLE001
        pass

    dsr_pairs = [(lbl, dsr_normalize(lbl)) for lbl in labels]
    whisper_pairs = []
    whisper_error = None
    if avail.get("whisper_normalize"):
        try:
            whisper_pairs = [(lbl, whisper_normalize(lbl)) for lbl in labels]
        except Exception as exc:  # noqa: BLE001
            whisper_error = f"{type(exc).__name__}: {exc}"
    else:
        whisper_error = "openai-whisper not importable in this interpreter"

    dsr_map = dict(dsr_pairs)
    whisper_map = dict(whisper_pairs)

    # ---- per-normaliser summary -------------------------------------------
    def summarise(pairs):
        empty = _empty_check(pairs)
        coll = _collisions(pairs)
        return {
            "n_labels": len(pairs),
            "n_empty": empty["n_empty"],
            "empty_labels": empty["labels"],
            "n_collision_groups": coll["n_collision_groups"],
            "n_labels_affected_by_collision": coll["n_labels_affected"],
            "collision_groups": coll["groups"],
            "n_distinct_outputs": len({n for _r, n in pairs}),
            "clean": empty["n_empty"] == 0 and coll["n_collision_groups"] == 0,
        }

    dsr_summary = summarise(dsr_pairs)
    whisper_summary = summarise(whisper_pairs) if whisper_pairs else {
        "n_labels": 0, "n_empty": None, "empty_labels": [],
        "n_collision_groups": None, "n_labels_affected_by_collision": None,
        "collision_groups": {}, "n_distinct_outputs": None, "clean": None,
        "error": whisper_error,
    }

    # ---- focused category checks ------------------------------------------
    def cat(kind):
        labels_of_kind = [l for l in labels if kind in kinds_of[l]]
        return labels_of_kind

    checks = {}
    for name in ("letter", "digit", "command_word", "common_word", "uncommon_word"):
        sel = cat(name)
        checks[name] = {
            "dsr": _category_report(sel, dsr_map, lambda _l: True),
            "whisper": _category_report(sel, whisper_map, lambda _l: True) if whisper_map else None,
        }

    abbrev = [l for l in labels if _is_abbreviation(l)]
    checks["abbreviation"] = {
        "definition": "all-caps multi-character label, or label containing '.'",
        "labels": abbrev,
        "dsr": _category_report(abbrev, dsr_map, lambda _l: True),
        "whisper": _category_report(abbrev, whisper_map, lambda _l: True) if whisper_map else None,
    }

    hyphenated = sorted(l for l in labels if "-" in l)
    checks["hyphenated"] = {
        "definition": ("labels containing a hyphen. dsr-norm-v1.1 maps the hyphen to a single "
                       "space by design, so a hypothesis that writes 'x ray' is not punished "
                       "for dropping the hyphen from 'X-ray'."),
        "n_labels": len(hyphenated),
        "policy": "hyphen -> space (symmetric on reference and hypothesis)",
        "table": [{"raw_label": l, "dsr_normalized": dsr_map[l],
                   "whisper_normalized": whisper_map.get(l)} for l in hyphenated],
        "dsr": _category_report(hyphenated, dsr_map, lambda _l: True),
        "whisper": (_category_report(hyphenated, whisper_map, lambda _l: True)
                    if whisper_map else None),
    }

    # ---- the mapping table (the audit's ground truth) ----------------------
    mapping = []
    for lbl in labels:
        codes = sorted(codes_of[lbl])
        mapping.append({
            "raw_label": lbl,
            "codes": codes,
            "kind": kinds_of[lbl],
            "is_abbreviation": _is_abbreviation(lbl),
            "dsr_normalized": dsr_map[lbl],
            "whisper_normalized": whisper_map.get(lbl),
            "whisper_changed": (whisper_map[lbl] != lbl.lower()) if whisper_map else None,
        })

    # ---- verdict -----------------------------------------------------------
    whisper_ok = bool(whisper_summary.get("clean"))
    dsr_ok = bool(dsr_summary.get("clean"))

    if not whisper_pairs:
        verdict_reason = f"Whisper normalizer could not run ({whisper_error}); cannot certify it."
    elif whisper_ok:
        verdict_reason = "Whisper EnglishTextNormalizer is collision- and empty-free on all 449 labels."
    else:
        bits = []
        if whisper_summary["n_empty"]:
            bits.append(f"{whisper_summary['n_empty']} empty output(s)")
        if whisper_summary["n_collision_groups"]:
            bits.append(f"{whisper_summary['n_collision_groups']} collision group(s) "
                        f"affecting {whisper_summary['n_labels_affected_by_collision']} labels")
        verdict_reason = "Whisper EnglishTextNormalizer is unsafe here: " + ", ".join(bits) + "."

    # The protocol normaliser is dsr_normalize whenever Whisper fails, and anyway
    # whenever we want a version-independent, dependency-free metric.
    selected = "dsr_normalize" if (not whisper_ok or dsr_ok) else "whisper_normalize"

    audit = {
        "schema_version": "1.0",
        "audit": "normalizer_collision_audit",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "purpose": ("Prove that the reference labels of the 449-word UASpeech vocabulary remain "
                    "distinct and non-empty after normalisation, before freezing the CER metric."),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "openai_whisper_version": whisper_ver,
            "dsr_normalizer_version": NORMALIZER_VERSION,
            "cuda_visible_devices": "<not used: pure CPU audit>",
            "normalizers_available": avail,
        },
        "vocabulary": {
            "source": "doc/speaker_wordlist.xls :: Word_filename",
            "n_prompt_codes": len(word_tbl),
            "n_distinct_raw_labels": len(labels),
            "n_labels_with_multiple_codes": sum(1 for v in codes_of.values() if len(v) > 1),
            "kinds": {k: len(cat(k)) for k in
                      ("letter", "digit", "command_word", "common_word", "uncommon_word")},
        },
        "normalizers": {
            "dsr_normalize": {
                "version": NORMALIZER_VERSION,
                "spec": ("Unicode NFKC -> lowercase -> punctuation (including the hyphen) to "
                         "space -> whitespace collapse. The hyphen rule is part of the v1.1 "
                         "contract: 'X-ray' -> 'x ray'."),
                "hyphen_policy": "hyphen becomes a space",
                "preserves": ["standalone articles a / an / the",
                              "digit labels as words (no numeral expansion)",
                              "abbreviation labels (no expansion)",
                              "single-letter labels"],
                **dsr_summary,
            },
            "whisper_normalize": {
                "package": "openai-whisper",
                "class": "whisper.normalizers.EnglishTextNormalizer",
                "version": whisper_ver,
                "error": whisper_error,
                **whisper_summary,
            },
        },
        "checks": {
            "empty_output": {
                "dsr": dsr_summary["n_empty"],
                "whisper": whisper_summary.get("n_empty"),
                "policy": "any empty output disqualifies a normaliser",
            },
            "many_to_one_collision": {
                "dsr": dsr_summary["n_collision_groups"],
                "whisper": whisper_summary.get("n_collision_groups"),
                "policy": "any collision disqualifies a normaliser",
            },
            "by_sublist": checks,
        },
        "mapping": mapping,
        "verdict": {
            "whisper_clean": whisper_ok,
            "dsr_clean": dsr_ok,
            "reason": verdict_reason,
            "selected_normalizer": selected,
            "selected_function": "src.eval.dsr_metrics.dsr_normalize"
                                 if selected == "dsr_normalize"
                                 else "src.eval.dsr_metrics.whisper_normalize",
            "applies_to": "both ref_text and hyp_text — the SAME function must be used for both",
            "requires_switch_per_mandate": (not whisper_ok),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(out),
        "n_labels": len(labels),
        "dsr": {"empty": dsr_summary["n_empty"], "collisions": dsr_summary["n_collision_groups"]},
        "whisper": {"empty": whisper_summary.get("n_empty"),
                    "collisions": whisper_summary.get("n_collision_groups"),
                    "error": whisper_error},
        "verdict": verdict_reason,
        "selected": selected,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
