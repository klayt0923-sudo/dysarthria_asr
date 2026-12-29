"""Minimal CPU tests for Table 1 six-system error-dissection hard gates."""
from __future__ import annotations

import pytest

from scripts import dissect_table1_6systems as d


def test_align_counts_and_repeat():
    assert d.align_counts("a b c".split(), "a x c y".split()) == (1, 0, 1)
    assert d.align_counts("a b".split(), "a".split()) == (0, 1, 0)
    assert d.align_counts([], "a".split()) == (0, 0, 1)
    assert d.has_repeat3("x y y y".split())
    assert not d.has_repeat3("x y x y".split())


def test_hard_assertion_tolerance():
    d.assert_close(0.123456789, 0.123456789 + 5e-10, "metric")
    with pytest.raises(ValueError):
        d.assert_close(0.123456789, 0.123456789 + 1e-8, "metric")


def test_deidentification_guard():
    d.assert_clean('{"aggregate": 0.42}', "clean")
    for bad in ('"ref_text": "x"', '"hyp_text": "x"', '"spk_anon": "x"',
                'SPK_' + '012', '/' + 'data' + '/private/x',
                'C:' + '\\private\\x', 'C' + 'F' + '0' + '2'):
        with pytest.raises(ValueError):
            d.assert_clean(bad, "leak")
