"""EXP003 localization-surgery probes (B3_d1 / FT_EncOnly / FT_DecOnly / V1_r32 / V1_p8) CPU tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models import exp003_loc_probes as LOC  # noqa: E402
from src.models.exp003_adapters import inject_variant as legacy_inject  # noqa: E402
from src.models.exp003_v2_adapters import (CheckpointMismatchError,  # noqa: E402
                                           v2_forward)
from src.train import engine_v2 as E  # noqa: E402
from src.train import run_exp003_v2_d1 as D1  # noqa: E402


def _tiny_model(seed=0):
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(seed)
    cfg = WhisperConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=128,
        pad_token_id=2, eos_token_id=2, bos_token_id=1, decoder_start_token_id=1,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0)
    m = WhisperForConditionalGeneration(cfg)
    m.generation_config.begin_suppress_tokens = None
    m.generation_config.suppress_tokens = None
    m.generation_config.forced_decoder_ids = None
    m.generation_config.max_length = 64
    return m


def _tiny_loc(variant, seed=0):
    m = _tiny_model(seed)
    LOC.inject_loc_probe(m, variant, seed=42)
    return m


def _meta_whisper_small():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    cfg = WhisperConfig(
        vocab_size=51864, d_model=768, encoder_layers=12, decoder_layers=12,
        encoder_attention_heads=12, decoder_attention_heads=12,
        encoder_ffn_dim=3072, decoder_ffn_dim=3072, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=448,
        pad_token_id=50257, eos_token_id=50257, bos_token_id=50257,
        decoder_start_token_id=50258)
    with torch.device("meta"):
        m = WhisperForConditionalGeneration(cfg)
    return m


def _tiny_batch(n=1, seed=3, valid=60):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(n, 80, 3000, generator=g) * 0.5
    labels = torch.tensor([[1, 5, 6, 2]] * n, dtype=torch.long)
    mask = torch.zeros(n, 1500, dtype=torch.bool)
    mask[:, :valid] = True
    return feats, labels, mask


def test_loc_exact_params_and_structural_freeze():
    expected = {"B3_d1": 241734144, "FT_EncOnly": 88154112,
                "FT_DecOnly": 153580032, "V1_r32": 12976128, "V1_p8": 3244032}
    assert dict(LOC.EXPECTED_TRAINABLE_LOC) == expected
    for v, want in expected.items():
        m = _meta_whisper_small()
        LOC.inject_loc_probe(m, v, seed=42)
        n = LOC.assert_expected_loc_params(m, v)
        assert n == want, (v, n, want)
        assert m._v2_handle["variant"] == v
        assert m._v2_handle["trainable_params"] == want
    # D1 dispatch/registration
    assert "src/models/exp003_loc_probes.py" in D1.CODE_FILES
    for v in expected:
        assert v in D1.SUPPORTED_VARIANTS
        assert D1.LOC_EXPECTED_TRAINABLE[v] == expected[v]
    assert D1.patience_for_variant("V1_p8", {"early_stopping_patience": 4}) == 8
    assert D1.patience_for_variant("V1", {"early_stopping_patience": 4}) == 4

    # tiny-model trainable sets
    for v in ("B3_d1", "FT_EncOnly", "FT_DecOnly"):
        m = _tiny_loc(v)
        if v == "B3_d1":
            assert all(p.requires_grad for p in m.parameters())
            assert m.proj_out.weight is m.model.decoder.embed_tokens.weight
            opt0 = LOC.make_optimizer(m, v)
            ids0 = [id(p) for p in opt0.param_groups[0]["params"]]
            assert len(ids0) == len(set(ids0))
            assert sum(p.numel() for p in opt0.param_groups[0]["params"]) == sum(
                p.numel() for p in m.parameters() if p.requires_grad)
        elif v == "FT_EncOnly":
            enc_ids = {id(p) for p in m.model.encoder.parameters()}
            train_ids = {id(p) for p in m.parameters() if p.requires_grad}
            assert train_ids == enc_ids
            assert sum(1 for p in m.model.decoder.parameters() if p.requires_grad) == 0
            assert sum(1 for p in m.proj_out.parameters() if p.requires_grad) == 0
            assert not m.proj_out.weight.requires_grad
            assert not m.model.decoder.embed_tokens.weight.requires_grad
        else:
            enc_ids = {id(p) for p in m.model.encoder.parameters()}
            assert sum(1 for p in m.model.encoder.parameters() if p.requires_grad) == 0
            assert not any(p.requires_grad for p in m.model.encoder.parameters())
            assert not any(id(p) in enc_ids for p in m.parameters() if p.requires_grad)
            # tied decoder embedding <-> proj_out weight is one unique trainable tensor
            assert m.proj_out.weight is m.model.decoder.embed_tokens.weight
            assert m.proj_out.weight.requires_grad
            uniq = {id(p): p for p in list(m.model.decoder.parameters()) + list(m.proj_out.parameters())
                    if p.requires_grad}
            train_ids = {id(p) for p in m.parameters() if p.requires_grad}
            assert train_ids == set(uniq)
            # optimizer must not register the tied tensor twice
            opt = LOC.make_optimizer(m, v)
            ids = [id(p) for p in opt.param_groups[0]["params"]]
            assert len(ids) == len(set(ids))
            assert sum(p.numel() for p in opt.param_groups[0]["params"]) == sum(
                p.numel() for p in m.parameters() if p.requires_grad)

    # V1_r32 target structure + V1_p8 identical to V1
    mr = _tiny_loc("V1_r32")
    n_targets = 0
    for name, mod in mr.named_modules():
        if name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "out_proj",
                                       "fc1", "fc2"):
            assert mod.r == 32
            assert abs(mod.scaling - 2.0) < 1e-9
            n_targets += 1
    assert n_targets == 16  # tiny: 1 encoder + 1 decoder layer all V1 targets
    assert all("lora_" in n for n, p in mr.named_parameters()
               if p.requires_grad)
    torch.manual_seed(0)
    base_a = _tiny_model(0)
    legacy_inject(base_a, "V1")
    torch.manual_seed(0)
    base_b = _tiny_model(0)
    LOC.inject_loc_probe(base_b, "V1_p8")
    sd_a, sd_b = base_a.state_dict(), base_b.state_dict()
    assert list(sd_a.keys()) == list(sd_b.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), k


def test_loc_step0_logits_equal_base():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    base = _tiny_model(seed=0).eval()
    with torch.no_grad():
        bl = base(input_features=x, decoder_input_ids=ids).logits
    for v in LOC.LOC_PROBE_VARIANTS:
        m = _tiny_loc(v).eval()
        with torch.no_grad():
            lg = m(input_features=x, decoder_input_ids=ids).logits
        assert float((lg - bl).abs().max()) == 0.0, v


def test_loc_optimizer_hparam_groups_and_grad_flow():
    for v in LOC.LOC_PROBE_VARIANTS:
        m = _tiny_loc(v)
        opt = LOC.make_optimizer(m, v, lr=1e-4, weight_decay=0.01)
        assert len(opt.param_groups) == 1
        grp = opt.param_groups[0]
        if v in LOC.FULL_FT_VARIANTS:
            assert grp["lr"] == pytest.approx(1e-5)
            assert grp["weight_decay"] == pytest.approx(0.01)
        else:
            assert grp["lr"] == pytest.approx(1e-4)
            assert grp["weight_decay"] == pytest.approx(0.01)
        ids = [id(p) for p in grp["params"]]
        assert len(ids) == len(set(ids))
        assert set(ids) == {id(p) for p in m.parameters() if p.requires_grad}

        feats, labels, mask = _tiny_batch()
        opt.zero_grad(set_to_none=True)
        with v2_forward(valid_mask=mask):
            loss = m(input_features=feats, labels=labels).loss
        loss.backward()
        if v == "B3_d1":
            assert all(p.grad is not None and float(p.grad.detach().abs().sum()) > 0
                       for p in m.parameters())
        elif v == "FT_EncOnly":
            assert all(p.grad is not None and float(p.grad.detach().abs().sum()) > 0
                       for p in m.model.encoder.parameters())
            assert all(p.grad is None for p in m.model.decoder.parameters())
            assert all(p.grad is None for p in m.proj_out.parameters())
        elif v == "FT_DecOnly":
            assert all(p.grad is None for p in m.model.encoder.parameters())
            assert all(p.grad is not None and float(p.grad.detach().abs().sum()) > 0
                       for p in m.model.decoder.parameters())
            assert all(p.grad is not None and float(p.grad.detach().abs().sum()) > 0
                       for p in m.proj_out.parameters())
        else:
            # LoRA-only: base strictly frozen (no grad), LoRA params receive grad
            for n, p in m.named_parameters():
                if "lora_" in n:
                    assert p.requires_grad and p.grad is not None, (v, n)
                else:
                    assert not p.requires_grad and p.grad is None, (v, n)
            lora_b = [p for n, p in m.named_parameters() if "lora_B" in n]
            assert any(float(p.grad.detach().abs().sum()) > 0 for p in lora_b)


def test_loc_strict_checkpoint_restore(tmp_path):
    feats, labels, mask = _tiny_batch()
    for v in LOC.LOC_PROBE_VARIANTS:
        m = _tiny_loc(v)
        opt = LOC.make_optimizer(m, v, lr=1e-4, weight_decay=0.01)
        meta = {"variant": v, "fold": "fold_05", "seed": 42, "precision": "bf16",
                "config_sha256": "cfg-x", "base_sha256": "base-x"}
        cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
               "seed": 42, "fold": "fold_05", "precision": "bf16",
               "config_sha256": "cfg-x", "base_sha256": "base-x"}
        eng = E.EngineV2(m, opt, None, dict(cfg), device="cpu", meta=dict(meta))

        def bp(step):
            return {"id": step}

        def lf(batch):
            with v2_forward(valid_mask=mask, routes=eng.routes):
                return m(input_features=feats, labels=labels).loss

        eng.run(1, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1],
                ckpt_dir=tmp_path / v)
        ck = torch.load(tmp_path / v / "ckpt.pt", map_location="cpu", weights_only=False)
        best = torch.load(tmp_path / v / "best.pt", map_location="cpu", weights_only=False)
        assert ck["meta"]["variant"] == v and best["meta"]["variant"] == v
        assert len(ck["model"]) > 0 and set(ck["model"]) == set(best["model"])
        # positive strict restore
        m2 = _tiny_loc(v)
        o2 = LOC.make_optimizer(m2, v, lr=1e-4, weight_decay=0.01)
        e2 = E.EngineV2(m2, o2, None, dict(cfg), device="cpu", meta=dict(meta))
        assert e2.load(tmp_path / v) is True
        # missing trainable key -> hard failure on ckpt and best
        k = next(iter(ck["model"]))
        bad = dict(ck)
        bad["model"] = {kk: x for kk, x in ck["model"].items() if kk != k}
        torch.save(bad, tmp_path / v / "ckpt.pt")
        m3 = _tiny_loc(v)
        o3 = LOC.make_optimizer(m3, v, lr=1e-4, weight_decay=0.01)
        e3 = E.EngineV2(m3, o3, None, dict(cfg), device="cpu", meta=dict(meta))
        with pytest.raises(CheckpointMismatchError):
            e3.load(tmp_path / v)
        torch.save(ck, tmp_path / v / "ckpt.pt")
        # mutated key shape -> hard failure as well
        bad_shape = dict(ck)
        bad_shape["model"] = dict(ck["model"])
        bad_shape["model"][k] = ck["model"][k][:1] if ck["model"][k].dim() > 0 else \
            ck["model"][k].reshape(1)
        torch.save(bad_shape, tmp_path / v / "ckpt.pt")
        m5 = _tiny_loc(v)
        o5 = LOC.make_optimizer(m5, v, lr=1e-4, weight_decay=0.01)
        e5 = E.EngineV2(m5, o5, None, dict(cfg), device="cpu", meta=dict(meta))
        with pytest.raises(CheckpointMismatchError):
            e5.load(tmp_path / v)
        torch.save(ck, tmp_path / v / "ckpt.pt")
        kb = next(iter(best["model"]))
        badb = dict(best)
        badb["model"] = {kk: x for kk, x in best["model"].items() if kk != kb}
        torch.save(badb, tmp_path / v / "best.pt")
        m4 = _tiny_loc(v)
        o4 = LOC.make_optimizer(m4, v, lr=1e-4, weight_decay=0.01)
        e4 = E.EngineV2(m4, o4, None, dict(cfg), device="cpu", meta=dict(meta))
        assert e4.load(tmp_path / v) is True
        with pytest.raises(CheckpointMismatchError):
            e4.load_best(tmp_path / v)
