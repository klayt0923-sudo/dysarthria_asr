"""Regression test for EXP003 day report Table C patient-field mapping."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "experiments/exp_003_v2/reports/exp003_day_20261226.json"


def test_table_c_patient_fields_read_dysarthric_subobject():
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    curves = rep["table_C_eos_curves"]
    n = 0
    for variant, cv in curves.items():
        for delta, item in cv.items():
            if item is None:
                continue
            n += 1
            dys = item["dysarthric"]
            # aliases used by the EOS composition table must strictly equal the
            # patient (dysarthric) cohort sub-object, not the mixed top-level fields
            assert item["patient_exact_acc"] == dys["exact_acc"], (variant, delta)
            assert item["patient_empty_rate"] == dys["empty_rate"], (variant, delta)
            assert item["patient_multi_ins_rate"] == dys["multi_ins_rate"], (variant, delta)
    assert n == 72
    x = curves["X2_F1"]["3.0"]
    assert x["patient_exact_acc"] == 0.510784
    assert x["patient_empty_rate"] == 0.020098
    assert x["patient_multi_ins_rate"] == 0.000981
    # WER/CER/cohort fields must remain unchanged by the field-mapping fix
    assert x["patient_macro_wer"] == 0.509205
    assert x["patient_macro_cer"] == 0.411153
    assert x["dysarthric"]["exact_acc"] == 0.510784
