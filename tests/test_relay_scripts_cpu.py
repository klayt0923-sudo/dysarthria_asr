"""CPU-only checks for the three relay scripts (no audio, no weights, no GPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_first_word_protected_eos_bias_only_after_lexical_token():
    import table1_eos_sensitivity as EOS
    lex = torch.zeros(10, dtype=torch.bool)
    lex[5] = True
    proc = EOS.FirstWordProtectedEOSBias(eos_id=9, delta=3.0, lexical=lex)
    scores = torch.zeros(1, 10)
    ids = torch.tensor([[1, 2]])
    out = proc(ids, scores)
    assert float(out[0, 9]) == 0.0, "EOS bias must be withheld before first word"
    assert float(out[0, 5]) == 0.0
    scores2 = torch.zeros(1, 10)
    out2 = proc(torch.tensor([[1, 2, 5]]), scores2)
    assert float(out2[0, 9]) == pytest.approx(3.0)
    assert float(out2[0, 5]) == 0.0
    assert float(scores2[0, 9]) == 0.0, "caller scores must not be mutated"


def test_table3_report_merges_reference_and_new_variants(tmp_path):
    import table3_w2_ablation as T3
    out = tmp_path / "new"
    (out / "diag").mkdir(parents=True)
    for fold in T3.FOLDS:
        for variant in T3.NEW_VARIANTS:
            sweep = []
            for delta, wer, cer, cwer, ccer in (
                    (0.0, 0.40, 0.30, 0.04, 0.02),
                    (3.0, 0.38, 0.29, 0.04, 0.02),
                    (4.0, 0.38, 0.29, 0.04, 0.02),
                    (5.0, 0.39, 0.295, 0.04, 0.02)):
                sweep.append({"delta": delta, "cohorts": {
                    "dysarthric": {"macro_speaker_wer": wer,
                                   "macro_speaker_cer": cer},
                    "control": {"macro_speaker_wer": cwer,
                                "macro_speaker_cer": ccer}}})
            p = out / "diag" / f"{fold}__{variant}.json"
            p.write_text(json.dumps({"eos_sweep": sweep}), encoding="utf-8")
    ref = REPO / "experiments/exp_003_v2/reports"
    rep = tmp_path / "reports"
    rep.mkdir()
    for name in ("wallbreakers_2fold.json", "localization_surgery.json",
                 "w2_core_ablation_2fold.json"):
        (rep / name).write_text((ref / name).read_text(encoding="utf-8"), encoding="utf-8")
    report = T3.build_report(out, rep)
    assert set(report["variants"]) == set(T3.ALL_VARIANTS)
    assert report["variants"]["W2_no_proj"]["trainable"] == 3640320
    assert report["variants"]["W1"]["delta"]["0.0"]["patient_macro_wer"] == pytest.approx(0.558624)
    assert report["variants"]["W2_no_dora"]["delta"]["3.0"]["patient_macro_wer"] == pytest.approx(0.38)
    assert (rep / "table3_w2_ablation_2fold.json").is_file()
    assert (rep / "table3_w2_ablation_2fold.md").is_file()


def test_table2b_block2_zero_leakage_check_only():
    from src.train import run_table2b_block2 as B
    proto = B.build_protocol(
        REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz",
        REPO / "experiments/exp_001_baseline/block2_split.csv",
        REPO / "experiments/exp_001_baseline/block2_ctest_pbdsr2024.csv",
        REPO / "experiments/exp_001_baseline/canonical_155_prompts.json")
    c = proto["counts"]
    assert c["test"] == 3821 and c["ctest"] == 2321
    assert c["train_D13_C13"] + c["val_D13_C13"] == 14245
    assert c["train_D13_C123"] + c["val_D13_C123"] == 17560
    assert not (set(proto["test_ids"]) & set(proto["pools"]["D13+C13"]["train"]))
    assert not (set(proto["test_ids"]) & set(proto["pools"]["D13+C123"]["train"]))
    assert set(proto["ctest_ids"]) <= set(proto["test_ids"])
