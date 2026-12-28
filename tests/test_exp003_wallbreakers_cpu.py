"""CPU tests for EXP003 wallbreaker variants W1/W2/W3 (exact params, step-0,
PiSSA+DoRA strict restore, tied frozen head, nonzero/finite gradients, D1 wiring)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models import exp003_wallbreakers as WB  # noqa: E402
from src.models.exp003_v2_adapters import (v2_forward, v2_load_state_dict,  # noqa: E402
                                           v2_state_dict)
from src.train import run_exp003_v2_d1 as D1  # noqa: E402
from src.models import exp003_eos_gate as EG  # noqa: E402


def _cfg(vocab=64, d=32, layers=1, ffn=64, heads=2, max_t=128):
    from transformers import WhisperConfig
    return WhisperConfig(
        vocab_size=vocab, d_model=d, encoder_layers=layers, decoder_layers=layers,
        encoder_attention_heads=heads, decoder_attention_heads=heads,
        encoder_ffn_dim=ffn, decoder_ffn_dim=ffn, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=max_t,
        pad_token_id=2, eos_token_id=2, bos_token_id=1, decoder_start_token_id=1,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0)


def _tiny_model(seed=0):
    from transformers import WhisperForConditionalGeneration
    torch.manual_seed(seed)
    m = WhisperForConditionalGeneration(_cfg())
    m.generation_config.begin_suppress_tokens = None
    m.generation_config.suppress_tokens = None
    m.generation_config.forced_decoder_ids = None
    m.generation_config.max_length = 64
    return m


def _tiny_wb(variant, seed=0):
    m = _tiny_model(seed)
    WB.inject_wallbreaker(m, variant, seed=42)
    return m


def _meta_small():
    from transformers import WhisperForConditionalGeneration
    cfg = _cfg(vocab=51864, d=768, layers=12, ffn=3072, heads=12, max_t=448)
    with torch.device("meta"):
        return WhisperForConditionalGeneration(cfg)


def _batch(seed=3):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(1, 80, 3000, generator=g) * 0.5
    labels = torch.tensor([[1, 5, 6, 2]], dtype=torch.long)
    mask = torch.zeros(1, 1500, dtype=torch.bool)
    mask[:, :60] = True
    return feats, labels, mask


def test_wallbreaker_exact_params_tied_freeze_and_optimizer():
    want = {"W1": 4279680, "W2": 4482432, "W3": 4441104, "W2_core": 3446784,
            "W2_no_dora": 4279680, "W2_no_pissa": 4482432,
            "W2_no_proj": 3640320, "W2_no_conv_ln": 4288896}
    assert dict(WB.EXPECTED_TRAINABLE_WB) == want
    for v, n in want.items():
        m = _meta_small()
        WB.inject_wallbreaker(m, v, seed=42)
        assert WB.assert_expected_wallbreaker_params(m, v) == n
        assert m._v2_handle["variant"] == v and m._v2_handle["trainable_params"] == n
        # D1 wiring
        assert "src/models/exp003_wallbreakers.py" in D1.CODE_FILES
        assert v in D1.SUPPORTED_VARIANTS
        assert D1.WB_EXPECTED_TRAINABLE[v] == n
        assert D1.patience_for_variant(v, {"early_stopping_patience": 4}) == 6
    for v in ("W1", "W2", "W3"):
        m = _tiny_wb(v)
        assert m.proj_out.weight is m.model.decoder.embed_tokens.weight
        assert not m.proj_out.weight.requires_grad
        assert not m.model.decoder.embed_tokens.weight.requires_grad
        # all LayerNorms in enc/dec unfrozen, exact count 62 on real model
        ln = [mod for mod in list(m.model.encoder.modules()) + list(m.model.decoder.modules())
              if isinstance(mod, nn.LayerNorm)]
        assert len(ln) >= 1
        for l in ln:
            assert all(p.requires_grad for p in l.parameters())
        opt = WB.make_optimizer(m, v)
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
        assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
        assert opt.param_groups[1]["lr"] == pytest.approx(1e-5)
        assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(ids) == len(set(ids))
        assert set(ids) == {id(p) for p in m.parameters() if p.requires_grad}


def test_w2_core_only_pissa_dora_no_extras_frozen_ln_and_optimizer():
    m = _tiny_wb("W2_core")
    assert m._v2_handle["variant"] == "W2_core"
    assert not isinstance(m.proj_out, WB.ProjOutBypass)
    assert not isinstance(m.model.encoder.conv2, WB.Conv2Bypass)
    assert not any(isinstance(x, WB.DiffCrossAttnWrapper) for x in m.modules())
    assert m.proj_out.weight is m.model.decoder.embed_tokens.weight
    assert not m.proj_out.weight.requires_grad
    lns = [x for x in list(m.model.encoder.modules()) + list(m.model.decoder.modules())
           if isinstance(x, nn.LayerNorm)]
    assert lns and not any(p.requires_grad for x in lns for p in x.parameters())
    opt = WB.make_optimizer(m, "W2_core")
    assert len(opt.param_groups) == 1
    g = opt.param_groups[0]
    assert g["lr"] == pytest.approx(1e-4) and g["weight_decay"] == pytest.approx(0.01)
    ids = [id(p) for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in m.parameters() if p.requires_grad}
    assert "W2_core" in D1.SUPPORTED_VARIANTS
    assert D1.WB_EXPECTED_TRAINABLE["W2_core"] == 3446784
    from src.train import run_table1_extra as X
    assert X.EXPECTED["W2_core"] == 3446784


def test_w2_ablation_component_gates_and_optimizer_groups():
    """Each Table 3 ablation removes exactly its declared W2 component."""
    m = _tiny_wb("W2_no_dora")
    assert not any(isinstance(x, WB.PiSSADoRALinear) for x in m.modules())
    assert any(isinstance(x, WB.PiSSALinear) for x in m.modules())
    assert isinstance(m.proj_out, WB.ProjOutBypass)
    assert isinstance(m.model.encoder.conv2, WB.Conv2Bypass)
    assert not any(hasattr(x, "m") and isinstance(x, WB.PiSSALinear) for x in m.modules())
    assert len(WB.make_optimizer(m, "W2_no_dora").param_groups) == 2

    m = _tiny_wb("W2_no_pissa")
    assert any(isinstance(x, WB.DoRALinear) for x in m.modules())
    assert isinstance(m.proj_out, WB.ProjOutBypass)
    assert isinstance(m.model.encoder.conv2, WB.Conv2Bypass)
    for x in m.modules():
        if isinstance(x, WB.DoRALinear):
            assert x.B.abs().sum() == 0 and x.m.requires_grad
    assert len(WB.make_optimizer(m, "W2_no_pissa").param_groups) == 2

    m = _tiny_wb("W2_no_proj")
    assert not isinstance(m.proj_out, WB.ProjOutBypass)
    assert isinstance(m.model.encoder.conv2, WB.Conv2Bypass)
    assert m.proj_out.weight is m.model.decoder.embed_tokens.weight
    assert not m.proj_out.weight.requires_grad
    assert len(WB.make_optimizer(m, "W2_no_proj").param_groups) == 2

    m = _tiny_wb("W2_no_conv_ln")
    assert isinstance(m.proj_out, WB.ProjOutBypass)
    assert not isinstance(m.model.encoder.conv2, WB.Conv2Bypass)
    lns = [x for x in list(m.model.encoder.modules()) + list(m.model.decoder.modules())
           if isinstance(x, nn.LayerNorm)]
    assert lns and not any(p.requires_grad for x in lns for p in x.parameters())
    assert len(WB.make_optimizer(m, "W2_no_conv_ln").param_groups) == 1
    for v in ("W2_no_dora", "W2_no_pissa", "W2_no_proj", "W2_no_conv_ln"):
        assert v in D1.SUPPORTED_VARIANTS
        assert D1.patience_for_variant(v, {"early_stopping_patience": 4}) == 6


def test_w2_ablation_save_restore_and_step0(tmp_path):
    from src.models.exp003_v2_adapters import v2_load_state_dict, v2_state_dict
    base = _tiny_model(seed=0).eval()
    g = torch.Generator().manual_seed(23)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        bl = base(input_features=x, decoder_input_ids=ids).logits
    for variant in ("W2_no_dora", "W2_no_pissa", "W2_no_proj", "W2_no_conv_ln"):
        m1 = _tiny_wb(variant, seed=0).eval()
        with torch.no_grad():
            l1 = m1(input_features=x, decoder_input_ids=ids).logits
        assert float((l1 - bl).abs().max()) < 1e-4, variant
        best = tmp_path / f"{variant}.pt"
        torch.save({"model": v2_state_dict(m1), "variant": variant}, best)
        payload = torch.load(best, map_location="cpu", weights_only=False)
        m2 = _tiny_wb(variant, seed=0).eval()
        v2_load_state_dict(m2, payload["model"], strict=True)
        with torch.no_grad():
            l2 = m2(input_features=x, decoder_input_ids=ids).logits
        assert float((l2 - l1).abs().max()) == 0.0, variant


def test_wallbreaker_step0_logits_equal_base():
    base = _tiny_model(seed=0).eval()
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        bl = base(input_features=x, decoder_input_ids=ids).logits
    for v in WB.WALLBREAKER_VARIANTS:
        m = _tiny_wb(v, seed=0).eval()
        with torch.no_grad():
            lg = m(input_features=x, decoder_input_ids=ids).logits
        d = float((lg - bl).abs().max())
        assert d < 1e-4, (v, d)


@pytest.mark.parametrize("variant", ["W2", "W2_core"])
def test_w2_pissa_dora_save_restore_logits_exact(tmp_path, variant):
    m1 = _tiny_wb(variant, seed=0).eval()
    g = torch.Generator().manual_seed(17)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        l1 = m1(input_features=x, decoder_input_ids=ids).logits
    state = v2_state_dict(m1)
    assert len(state) > 0
    # PiSSA W_res is frozen and intentionally NOT in trainable state; fresh
    # injection rebuilds the same deterministic PiSSA W_res before loading A/B/m.
    best = tmp_path / "best.pt"
    torch.save({"model": state, "variant": variant}, best)
    payload = torch.load(best, map_location="cpu", weights_only=False)
    m2 = _tiny_wb(variant, seed=0).eval()
    v2_load_state_dict(m2, payload["model"], strict=True)
    with torch.no_grad():
        l2 = m2(input_features=x, decoder_input_ids=ids).logits
    d = float((l2 - l1).abs().max())
    assert d == 0.0, d
    # verify no double residual base: reconstructed frozen W_res must match
    a = m1.model.encoder.layers[0].self_attn.q_proj.base_layer.weight
    b = m2.model.encoder.layers[0].self_attn.q_proj.base_layer.weight
    assert torch.equal(a, b)
    # DoRA magnitude exists as trainable parameters
    for name, mod in m1.named_modules():
        if isinstance(mod, WB.PiSSADoRALinear):
            assert mod.m.requires_grad and mod.m.numel() == mod.base_layer.out_features


def test_wallbreaker_single_backward_grads_finite_and_groups():
    feats, labels, mask = _batch()
    for v in ("W1", "W2", "W3"):
        m = _tiny_wb(v)
        opt = WB.make_optimizer(m, v)
        opt.zero_grad(set_to_none=True)
        with v2_forward(valid_mask=mask):
            loss = m(input_features=feats, labels=labels).loss
        assert torch.isfinite(loss)
        loss.backward()
        trainable = [p for p in m.parameters() if p.requires_grad]
        assert all(p.grad is not None for p in trainable), v
        assert all(torch.isfinite(p.grad).all() for p in trainable), v
        # Zero-initialised bottleneck paths (LoRA-A when B=0, AuroRA M when B=0,
        # Diff-CrossAttn Q/K when lambda=0, and the zero-init conv/proj up or
        # down side) naturally have zero gradient at Step-0; every other
        # trainable parameter must receive a strictly non-zero finite gradient.
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            s = float(p.grad.abs().sum())
            if s > 0:
                continue
            if v == "W1":
                allowed = ("lora_A" in name or name.endswith("proj_out.A")
                           or name.endswith("conv2.down.weight"))
            elif v == "W2":
                allowed = (name.endswith("proj_out.A")
                           or name.endswith("conv2.down.weight"))
            else:
                allowed = (name.endswith("proj_out.A")
                           or name.endswith("conv2.down.weight")
                           or name.endswith(".A") or ".M.weight" in name
                           or ".M.bias" in name or "q_noise" in name
                           or "k_noise" in name)
            assert allowed, (v, name, s)
        # LN grads nonzero; proj_out bypass B nonzero; conv bypass up nonzero
        ln_params = [p for mod in list(m.model.encoder.modules()) + list(m.model.decoder.modules())
                     if isinstance(mod, nn.LayerNorm) for p in mod.parameters() if p.requires_grad]
        assert all(float(p.grad.abs().sum()) > 0 for p in ln_params), v
        assert float(m.proj_out.B.grad.abs().sum()) > 0, v
        assert float(m.model.encoder.conv2.up.weight.grad.abs().sum()) > 0, v
        if v == "W1":
            assert float(m.proj_out.A.grad.abs().sum()) == 0.0  # B=0 at step0
        if v == "W2":
            # PiSSA A/B are non-zero-initialised; both must get non-zero grads
            got = 0
            for name, mod in m.named_modules():
                if isinstance(mod, WB.PiSSADoRALinear):
                    got += 1
                    assert float(mod.A.grad.abs().sum()) > 0, name
                    assert float(mod.B.grad.abs().sum()) > 0, name
                    assert float(mod.m.grad.abs().sum()) > 0, name
            assert got > 0
        if v == "W3":
            assert any(isinstance(mod, WB.DiffCrossAttnWrapper) for mod in m.modules())
            for name, mod in m.named_modules():
                if isinstance(mod, WB.DiffCrossAttnWrapper):
                    assert float(mod.lambda_h.grad.abs().sum()) > 0, name
                    break


def test_wallbreaker_stopgate_training_and_generate_integration():
    """W1/W2/W3 must keep StopGate able to tap Q/K/V from the last cross-attn
    and h from proj_out; training_loss() and generate(use_cache=True) must run."""
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    for v in WB.WALLBREAKER_VARIANTS:
        torch.manual_seed(42)
        cfg = WhisperConfig(
            vocab_size=64, d_model=32, encoder_layers=2, decoder_layers=2,
            encoder_attention_heads=4, decoder_attention_heads=4,
            encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
            max_source_positions=20, max_target_positions=128,
            decoder_start_token_id=61, eos_token_id=60, pad_token_id=60,
            bos_token_id=60, suppress_tokens=None, begin_suppress_tokens=None)
        m = WhisperForConditionalGeneration(cfg)
        WB.inject_wallbreaker(m, v, seed=42)
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        lex = torch.zeros(64, dtype=torch.bool)
        lex[:60] = True
        gate = EG.StopGate(lex, d=32, heads=4)
        feats = torch.randn(2, 80, 40)
        samples = [3200, 1600]
        labels = torch.full((2, 6), -100, dtype=torch.long)
        labels[0, :4] = torch.tensor([5, 6, 7, 60])
        labels[1, :3] = torch.tensor([8, 9, 60])
        loss = EG.training_loss(m, gate, feats, samples, labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   and float(p.grad.abs().sum()) > 0 for p in gate.parameters())
        gate.zero_grad(set_to_none=True)
        with torch.no_grad():
            y = EG.generate(m, gate, feats, samples, max_new_tokens=4, use_cache=True)
        assert y.shape[0] == 2


def test_pissa_scaled_projection_and_bfloat16_grad():
    torch.manual_seed(11)
    old = torch.nn.Linear(64, 48)
    p = WB.PiSSADoRALinear(old)
    w = old.weight.detach()
    assert (p.base_layer.weight @ p.A.T).norm() / w.norm() < 1e-5
    x = torch.randn(4, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = p(x)
        ref = old(x)
    torch.testing.assert_close(y.float(), ref.float(), atol=1e-4, rtol=1e-4)
    y.float().square().sum().backward()
    for v in (p.A, p.B, p.m):
        assert torch.isfinite(v.grad).all() and v.grad.norm() > 0


def test_pissa_fresh_engine_after_update(tmp_path):
    from src.train.engine_v2 import EngineV2
    from src.models.exp003_v2_adapters import CheckpointMismatchError
    def fresh():
        m = _tiny_wb("W2", seed=123).eval()
        return EngineV2(m, WB.make_optimizer(m, "W2"), None,
                        {"fold": "fold_05", "seed": 42, "precision": "bf16"})
    a, b = fresh(), fresh()
    x, y, _ = _batch()
    def logits(m):
        return m(input_features=x, decoder_input_ids=y, use_cache=False).logits
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = logits(a.model).float().square().mean()
    loss.backward()
    a.optimizer.step()
    a.state.best_step = a.state.successful_steps = 1
    a.save(tmp_path, is_best=True)
    a.optimizer.step()
    assert b.load(tmp_path)
    assert b.load_best(tmp_path)["loaded_best_step"] == 1
    a.load_best(tmp_path)
    with torch.no_grad():
        assert torch.equal(logits(a.model), logits(b.model))
    sd = v2_state_dict(a.model)
    sd[next(k for k in sd if k.endswith(".pissa_res_sha256"))][0] ^= 1
    with pytest.raises(CheckpointMismatchError):
        v2_load_state_dict(b.model, sd, strict=True)


def test_diff_zero_lambda_pretrained_nonzero_bias_and_context_cache():
    import inspect
    from transformers.cache_utils import EncoderDecoderCache, DynamicCache
    w = _tiny_wb("W3").eval().model.decoder.layers[0].encoder_attn
    h = torch.randn(2, 1, 32)
    a, b = torch.randn(2, 10, 32), torch.randn(2, 9, 32)
    key = "cache" if "cache" in inspect.signature(w.base_attn.forward).parameters else "past_key_values"
    cache = {key: EncoderDecoderCache(DynamicCache(), DynamicCache())}
    with torch.no_grad():
        w.out_proj.base.bias.uniform_(-.1, .1)
        w.out_proj.M.bias.uniform_(-.1, .1)
        w.out_proj.B.uniform_(-.1, .1)
        gold = w.base_attn(h, key_value_states=a)[0]
        assert torch.equal(gold, w(h, key_value_states=a)[0])
        w.lambda_h.fill_(1.)
        ref = w(h, key_value_states=a, **cache)[0]
        w(h, key_value_states=b)
        torch.testing.assert_close(ref, w(h, key_value_states=a, **cache)[0])
        w(h, key_value_states=-a)
        torch.testing.assert_close(ref, w(h, key_value_states=a, **cache)[0])
        def fail(*args):
            raise RuntimeError("injected failure")
        hook = w.base_attn.register_forward_hook(fail)
        n = len(w.v_proj._forward_hooks)
        try:
            with pytest.raises(RuntimeError, match="injected failure"):
                w(h, key_value_states=b)
        finally:
            hook.remove()
        assert len(w.v_proj._forward_hooks) == n


def test_diff_stopgate_cached_and_uncached_agree():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(2)
    cfg = WhisperConfig(vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=4, decoder_attention_heads=4,
                        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
                        max_source_positions=20, max_target_positions=128,
                        decoder_start_token_id=61, eos_token_id=60, pad_token_id=60,
                        bos_token_id=60, suppress_tokens=[60], begin_suppress_tokens=None)
    m = WhisperForConditionalGeneration(cfg)
    WB.inject_wallbreaker(m, "W3")
    m.requires_grad_(False).eval()
    gate = EG.StopGate(torch.arange(64) < 60, d=32, heads=4).eval()
    cross = m.model.decoder.layers[0].encoder_attn
    with torch.no_grad():
        cross.lambda_h.fill_(0.5)
        gate.cond.weight.normal_(std=.01)
        for counts in ([3200, 1600], [1600]):
            feats = torch.randn(len(counts), 80, 40)
            tr = {}
            a = EG.generate(m, gate, feats, counts, use_cache=True, max_new_tokens=5, trace=tr)
            b = EG.generate(m, gate, feats, counts, use_cache=False, max_new_tokens=5)
            assert torch.equal(a, b)
            assert tr["q"] == tr["h"] == tr["reads"] == 5
            assert tr["k"] == tr["v"] == 1
            for module in (cross.q_proj, cross.k_proj, cross.v_proj, m.proj_out):
                assert not module._forward_hooks


def test_w2_core_grads_all_pissa_params_nonzero_and_ln_frozen():
    feats, labels, mask = _batch()
    m = _tiny_wb("W2_core")
    opt = WB.make_optimizer(m, "W2_core")
    opt.zero_grad(set_to_none=True)
    with v2_forward(valid_mask=mask):
        loss = m(input_features=feats, labels=labels).loss
    assert torch.isfinite(loss)
    loss.backward()
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)
    assert all(torch.isfinite(p.grad).all() for p in trainable)
    assert all(float(p.grad.abs().sum()) > 0 for p in trainable)
    for name, mod in m.named_modules():
        if isinstance(mod, WB.PiSSADoRALinear):
            assert float(mod.A.grad.abs().sum()) > 0, name
            assert float(mod.B.grad.abs().sum()) > 0, name
            assert float(mod.m.grad.abs().sum()) > 0, name
