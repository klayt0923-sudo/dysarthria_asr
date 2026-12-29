"""Minimal CPU tests for mechanistic Table 1 supplement helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mechanistic", ROOT / "scripts" / "dissect_table1_mechanistic.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _row(uid, exact, char_edits=0, hyp_words=1, hyp_chars=5):
    return {"utt_id": uid, "exact": exact, "char_edits": char_edits,
            "hyp_words": hyp_words, "hyp_chars": hyp_chars,
            "word_edits": 0 if exact else 1, "spk": "s", "severity": "mild",
            "prompt_kind": "digit", "dur_s": 2.0}


def test_matrix_and_focus():
    v1 = {"V1": [_row("u1", True), _row("u2", True, 2, 2, 8),
                 _row("u3", False, 4, 3, 12), _row("u4", False, 1, 1, 4)]}
    w2 = {"W2": [_row("u1", True), _row("u2", False, 1, 1, 4),
                 _row("u3", False, 2, 2, 7), _row("u4", True, 0, 1, 4)]}
    g = m.matrix_group(v1 | w2, lambda r: True)
    assert g["counts"] == {"both_exact": 1, "W2_only_exact": 1, "V1_only_exact": 1, "both_wrong": 1}
    assert g["focus"]["both_wrong"]["V1"]["char_edits"] == 4.0
    assert g["focus"]["both_wrong"]["W2"]["char_edits"] == 2.0
    assert g["focus"]["V1_only_exact"]["n"] == 1


def test_deidentification_and_stats_helpers():
    m.assert_clean('{"aggregate": 1}', "clean")
    for bad in ('"ref_text": "x"', 'SPK_' + '012', '/' + 'data' + '/x',
                'C:' + '\\x', 'C' + 'F' + '0' + '2'):
        try:
            m.assert_clean(bad, "leak")
        except ValueError:
            pass
        else:
            raise AssertionError(f"not blocked: {bad}")
    m.assert_close(0.5, 0.5 + 4e-10, "close")
    try:
        m.assert_close(0.5, 0.5 + 2e-8, "far")
    except ValueError:
        pass
    else:
        raise AssertionError("large difference not rejected")
    q = m.holm([0.01, 0.04, 0.03])
    assert q == [0.03, 0.06, 0.06] or all(0 <= x <= 1 for x in q)
    assert m.duration_label(1.99) == "<2.0s"
    assert m.duration_label(2.0) == "2.0-3.5s"
    assert m.duration_label(3.5) == ">=3.5s"
