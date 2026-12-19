"""CPU tests for the EXP003 v0.2 D1 runner (tiny Whisper, no audio, no GPU).

Covers: pinned config + sha, dev-fold selection, test/Block-2 access refusal,
V0-V6 end-to-end forward/loss/best.pt restore, resume after interruption and the
budget abort.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.train import run_exp003_d1 as D1  # noqa: E402
from src.train.engine import Interrupted  # noqa: E402

FOLDS = REPO / "experiments/exp_001_baseline/loso_15fold.csv"
MANIFEST_CSV = REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"

MANIFEST = {
    "u1": {"spk_anon": "SPK_001", "cohort": "control", "word": "zulu", "mics": "5"},
    "u2": {"spk_anon": "SPK_001", "cohort": "control", "word": "up", "mics": "5"},
    "u3": {"spk_anon": "SPK_002", "cohort": "control", "word": "use", "mics": "5"},
    "u4": {"spk_anon": "SPK_003", "cohort": "dysarthric", "word": "zulu", "mics": "5"},
    "u5": {"spk_anon": "SPK_004", "cohort": "dysarthric", "word": "up", "mics": "5"},
}


def _tiny_factory():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(0)
    cfg = WhisperConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=32,
        pad_token_id=2, eos_token_id=2, bos_token_id=1, decoder_start_token_id=1)
    return WhisperForConditionalGeneration(cfg)


def _cfg():
    cfg, _sha = D1.load_pinned_config()
    c = copy.deepcopy(cfg)
    c["training"]["max_epochs"] = 2
    return c


def _feats(_u):
    return torch.zeros(80, 3000)


def _labels(ids):
    return torch.tensor([[3, 2]] * len(ids), dtype=torch.long)


def _decode(ids):
    return [MANIFEST[u]["word"] for u in ids]


def _run(variant, tmp_path, **kw):
    return D1.train_variant(
        variant, model_factory=_tiny_factory, train_ids=list(MANIFEST),
        val_ids=list(MANIFEST), manifest=MANIFEST, feats_fn=_feats,
        labels_fn=_labels, decode_fn=_decode, cfg=_cfg(),
        ckpt_dir=tmp_path / variant, device="cpu", **kw)


def test_config_is_pinned_and_locks_d1():
    cfg, digest = D1.load_pinned_config()
    assert digest == D1.PINNED_CONFIG_SHA256
    assert cfg["protocol"] == "loso_15fold_v1_1"
    assert cfg["training"]["max_new_tokens"] == 64
    assert cfg["loss"]["lambda_bal"] == 0.01 == D1.BALANCE_LAMBDA
    assert cfg["loss"]["balance_variants"] == ["V3", "V4"]
    assert cfg["d1"]["dev_folds"] == ["fold_05", "fold_08"]
    assert cfg["d1"]["variants"] == ["V0", "V1", "V2", "V3", "V4", "V5", "V6"]
    assert cfg["d1"]["budget_gpu_hours"] == 45.0


def test_select_dev_folds_seed42():
    folds, coverage = D1.select_dev_folds(FOLDS, seed=42)
    assert folds == ["fold_05", "fold_08"]
    assert coverage == 4          # mild, moderate, severe, profound covered


def test_test_role_is_forbidden():
    roles = D1.load_fold_roles(FOLDS)
    manifest = D1.load_manifest(MANIFEST_CSV)
    with pytest.raises(D1.TestAccessError):
        D1.role_ids(manifest, roles, "fold_05", "test")
    train_ids = D1.role_ids(manifest, roles, "fold_05", "train")
    val_ids = D1.role_ids(manifest, roles, "fold_05", "val")
    assert train_ids and val_ids
    assert D1.assert_no_test_leak(train_ids, manifest, roles, "fold_05")
    assert D1.assert_no_test_leak(val_ids, manifest, roles, "fold_05")
    test_spk = next(s for s, r in roles["fold_05"].items() if r == "test")
    test_utt = next(u for u, rec in manifest.items()
                    if rec["spk_anon"] == test_spk and "5" in (rec.get("mics") or "").split())
    with pytest.raises(D1.TestAccessError):
        D1.assert_no_test_leak([test_utt], manifest, roles, "fold_05")


def test_block2_protocol_is_forbidden():
    with pytest.raises(D1.TestAccessError):
        D1.guard_protocol("block2_ctest_pbdsr2024")
    assert D1.guard_protocol("loso_15fold_v1_1") is True


@pytest.mark.parametrize("variant", ["V0", "V1", "V2", "V3", "V4", "V5", "V6"])
def test_d1_cpu_e2e_forward_loss_best_pt(tmp_path, variant):
    meta = _run(variant, tmp_path)
    assert meta["loaded_best_step"] == meta["best_step"]
    assert meta["inference_model"].startswith("best.pt@step")
    assert meta["ckpt_sha256"] and meta["best_sha256"]
    assert meta["val_ce_loss"] == meta["val_ce_loss"]          # not NaN
    assert meta["val_ce_tokens"] > 0
    assert meta["val_patient_macro_wer"] is not None
    assert meta["val_control_macro_wer"] is not None
    assert (tmp_path / variant / "best.pt").exists()
    assert (tmp_path / variant / "ckpt.pt").exists()


def test_d1_resume_after_interruption(tmp_path):
    with pytest.raises(Interrupted):
        _run("V4", tmp_path, interrupt_after_eval=1)
    assert (tmp_path / "V4" / "ckpt.pt").exists()
    meta = _run("V4", tmp_path)
    assert meta["loaded_best_step"] == meta["best_step"]
    assert meta["best_step"] >= 1


def test_d1_budget_abort(tmp_path):
    with pytest.raises(D1.BudgetExceeded):
        _run("V0", tmp_path, budget_seconds=0.0)
