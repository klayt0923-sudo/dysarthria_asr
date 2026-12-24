"""EXP003 v2.0 CPU test suite (new file; old 106 tests are untouched)."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models import exp003_v2_adapters as A  # noqa: E402
from src.models.exp003_v2_adapters import (EXPECTED_TRAINABLE, LoRALinear,  # noqa: E402
                                           apply_dynamic_bias, current_bias,
                                           valid_frame_mask_from_samples,
                                           v2_forward, v2_load_state_dict,
                                           v2_state_dict, v2_state_keys)
from src.train import engine_v2 as E  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tiny_model(seed=0, dropout=0.0):
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(seed)
    cfg = WhisperConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=128,
        pad_token_id=2, eos_token_id=2, bos_token_id=1, decoder_start_token_id=1,
        dropout=dropout, attention_dropout=dropout, activation_dropout=dropout)
    m = WhisperForConditionalGeneration(cfg)
    m.generation_config.begin_suppress_tokens = None
    m.generation_config.suppress_tokens = None
    m.generation_config.forced_decoder_ids = None
    m.generation_config.max_length = 64
    return m


def _tiny_v2(variant, seed=0, init_seed=42):
    m = _tiny_model(seed=seed)
    A.inject_v2(m, variant, seed=init_seed)
    return m


def _meta_whisper_small():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    cfg = WhisperConfig(
        vocab_size=51865, d_model=768, encoder_layers=12, decoder_layers=12,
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


def _load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubTok:
    eot_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"w{int(i)}" for i in ids if int(i) != 2)


# ---------------------------------------------------------------------------
# 1) exact parameter assertions + shared init bitwise equality + step-0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["V1", "M1", "M2", "M3", "M4"])
def test_exact_trainable_params_meta_whisper_small(variant):
    m = _meta_whisper_small()
    A.inject_v2(m, variant, seed=42)
    n = A.assert_expected_params(m, variant)
    assert n == EXPECTED_TRAINABLE[variant]
    assert int(EXPECTED_TRAINABLE[variant]) == {
        "V1": 3244032, "M1": 3256336, "M2": 3256336,
        "M3": 3259412, "M4": 3259412}[variant]
    # deviation of one parameter must fail the hard assertion
    extra = torch.nn.Parameter(torch.zeros(1))
    m.register_parameter("_dummy_extra", extra)
    with pytest.raises(AssertionError):
        A.assert_expected_params(m, variant)


def test_shared_init_bitwise_identical_M1_to_M4():
    states = {}
    for v in ("M1", "M2", "M3", "M4"):
        m = _tiny_v2(v)
        states[v] = {k: tensor.detach().clone() for k, tensor in m.state_dict().items()
                     if ("router" not in k and "gate" not in k)}
    keys = set(states["M1"])
    for v in ("M2", "M3", "M4"):
        assert set(states[v]) == keys, f"shared keys differ for {v}"
        for k in keys:
            assert torch.equal(states["M1"][k], states[v][k]), f"{v}: {k} not bitwise equal"


def test_step0_logits_equal_base():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    base = _tiny_model(seed=0).eval()
    with torch.no_grad():
        base_logits = base(input_features=x, decoder_input_ids=ids).logits
    for v in ("V1", "M1", "M2", "M3", "M4"):
        m = _tiny_v2(v).eval()
        with torch.no_grad():
            logits = m(input_features=x, decoder_input_ids=ids).logits
        assert torch.isfinite(logits).all()
        diff = float((logits - base_logits).abs().max())
        assert diff == 0.0, f"{v}: step-0 max|delta logit|={diff}"


# ---------------------------------------------------------------------------
# 2) router/gate gradients after experts updated; h.detach() blocks LN flow
# ---------------------------------------------------------------------------
def test_router_gate_grads_and_h_detach():
    m = _tiny_v2("M3")
    feats, labels, mask = _tiny_batch()
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)

    # step 1: expert_B is still zero -> router/gate receive zero gradient
    opt.zero_grad(set_to_none=True)
    with v2_forward(valid_mask=mask):
        loss = m(input_features=feats, labels=labels).loss
    loss.backward()
    assert fc2.expert_B.grad is not None and float(fc2.expert_B.grad.abs().sum()) > 0
    r0 = fc2.router.weight.grad
    g0 = fc2.gate.weight.grad
    assert r0 is None or float(r0.abs().sum()) == 0.0
    assert g0 is None or float(g0.abs().sum()) == 0.0
    assert fc2.holder["h"].requires_grad is False
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert float(fc2.expert_B.detach().abs().sum()) > 0

    # step 2: experts are non-zero -> router and gate receive non-zero CE grads
    with v2_forward(valid_mask=mask):
        loss2 = m(input_features=feats, labels=labels).loss
    loss2.backward()
    assert fc2.router.weight.grad is not None and float(fc2.router.weight.grad.abs().sum()) > 0
    assert fc2.gate.weight.grad is not None and float(fc2.gate.weight.grad.abs().sum()) > 0
    assert fc2.holder["h"].requires_grad is False

    # module-level: router/gate depend on detached h only
    d = m.config.d_model
    ffn = m.config.encoder_ffn_dim
    h_leaf = torch.randn(1, 6, d, requires_grad=True)
    z = torch.randn(1, 6, ffn)
    mask_mod = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        fc2.expert_B.normal_(0.0, 0.05)
    fc2.holder["h"] = h_leaf.detach()
    fc2.router.weight.grad = None
    fc2.gate.weight.grad = None
    z = z.clone().requires_grad_(True)
    with v2_forward(valid_mask=mask_mod):
        out = fc2(z)
    loss_mod = out.sum()
    loss_mod.backward()
    assert h_leaf.grad is None, "router/gate gradient leaked through detached h"
    assert z.grad is not None and float(z.grad.abs().sum()) > 0
    assert fc2.router.weight.grad is not None and float(fc2.router.weight.grad.abs().sum()) > 0
    assert fc2.gate.weight.grad is not None and float(fc2.gate.weight.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------
# 3) P0-1 padding mask positive / negative
# ---------------------------------------------------------------------------
def test_valid_mask_from_samples_formula():
    m = valid_frame_mask_from_samples([160, 161, 16000, 480000, 1, 0])
    assert m.shape == (6, 1500)
    assert m.dtype == torch.bool
    # ceil(ceil(n/160)/2)
    exp = [1, 1, 50, 1500, 1, 0]
    for i, want in enumerate(exp):
        assert int(m[i].sum()) == want, (i, int(m[i].sum()), want)
        assert bool(m[i, :want].all()) and bool((~m[i, want:]).all())
    # silence inside the real duration stays valid: mask depends only on samples
    assert bool(m[2, 30])  # frame 30 is inside the 50 valid frames (not padding)


def test_p01_padding_values_do_not_affect_valid_outputs_or_stats():
    m = _tiny_v2("M2")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    torch.manual_seed(7)
    B, T = 2, 8
    d = m.config.d_model
    ffn = m.config.encoder_ffn_dim
    h1 = torch.randn(B, T, d)
    z1 = torch.randn(B, T, ffn)
    with torch.no_grad():
        fc2.expert_B.normal_(0.0, 0.05)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :5] = True
    mask[1, :3] = True
    routes1, stats1 = {}, {}
    fc2.holder["h"] = h1.detach()
    with v2_forward(valid_mask=mask, routes=routes1, stats=stats1):
        out1 = fc2(z1)
    h2, z2 = h1.clone(), z1.clone()
    h2[~mask] = torch.randn(int((~mask).sum()), d)
    z2[~mask] = torch.randn(int((~mask).sum()), ffn)
    routes2, stats2 = {}, {}
    fc2.holder["h"] = h2.detach()
    with v2_forward(valid_mask=mask, routes=routes2, stats=stats2):
        out2 = fc2(z2)
    assert torch.equal(out1[mask], out2[mask])
    key = "encoder.L0"
    assert torch.equal(routes1[key]["C"], routes2[key]["C"])
    assert routes1[key]["N"] == routes2[key]["N"] == int(mask.sum())
    assert stats1[key]["n_frames"] == stats2[key]["n_frames"] == int(mask.sum())
    assert sum(stats1[key]["combo_counts"].values()) == int(mask.sum())


# ---------------------------------------------------------------------------
# 4) P0-2 FP16 scaler overflow skip + hard abort
# ---------------------------------------------------------------------------
def _overflow_engine(overflow_attempts):
    m = _tiny_v2("M2")
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    sched = V2.make_scheduler(opt, 4, 0.1)
    scaler = torch.amp.GradScaler("cpu")
    eng = E.EngineV2(m, opt, sched,
                     {"steps_per_epoch": 4, "early_stopping_patience": 99,
                      "max_grad_norm": 1.0, "seed": 42,
                      "max_consecutive_overflows": 3}, device="cpu", scaler=scaler)
    attempt_log = []

    def batch_provider(step_idx):
        return {"id": int(step_idx)}

    def loss_fn(batch):
        idx = len(attempt_log)
        is_overflow = idx in overflow_attempts
        with v2_forward(valid_mask=mask, routes=eng.routes):
            loss = m(input_features=feats, labels=labels).loss
        routes_snapshot = {k: {"C": v["C"].clone(), "N": int(v["N"])}
                           for k, v in eng.routes.items()}
        attempt_log.append({"batch_id": batch["id"], "overflow": is_overflow,
                            "routes": routes_snapshot})
        if is_overflow:
            loss = loss * 1e35
        return loss

    def eval_fn():
        return {"val_ce_loss": 1.0}

    return eng, m, batch_provider, loss_fn, eval_fn, attempt_log


def test_p02_recoverable_overflow_skips_everything_and_retries_same_batch():
    eng, m, bp, lf, ev, log = _overflow_engine({0})
    res = eng.run(1, bp, lf, ev, eval_steps=[1], ckpt_dir=None)
    st = eng.state
    assert st.attempted_steps == 2 and st.successful_steps == 1 and st.overflow_skips == 1
    assert st.consecutive_overflows == 0
    assert eng.scheduler.last_epoch == 1
    assert eng.scaler is not None and st.scaler_scale == float(eng.scaler.get_scale()) == 32768.0
    assert [a["batch_id"] for a in log] == [1, 1], "same effective batch must be retried"
    assert [a["overflow"] for a in log] == [True, False]
    # dynamic_bias advanced only from the successful attempt's route counts
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    succ = log[1]["routes"]["encoder.L0"]
    C = succ["C"].to(torch.float64)
    N = succ["N"]
    assert int(round(float(C.sum()))) == 2 * N
    q = C / (2.0 * N)
    d = torch.sign(0.25 - q)
    d = d - d.mean()
    expected = (0.001 * d).to(torch.float32)
    assert torch.allclose(fc2.dynamic_bias.cpu(), expected, atol=1e-8, rtol=0)
    assert len(st.bias_trajectory) == 1
    assert res["overflow_skips"] == 1


def test_p02_three_consecutive_overflows_abort():
    eng, m, bp, lf, ev, log = _overflow_engine({0, 1, 2, 3})
    w_before = {k: v.clone() for k, v in v2_state_dict(m).items()}
    with pytest.raises(E.ScalerOverflowAbort):
        eng.run(1, bp, lf, ev, eval_steps=[1], ckpt_dir=None)
    st = eng.state
    assert st.attempted_steps == 3 and st.successful_steps == 0
    assert st.overflow_skips == 3 and st.consecutive_overflows == 3
    assert eng.scheduler.last_epoch == 0
    assert len(log) == 3 and all(a["batch_id"] == 1 for a in log)
    assert all(torch.equal(w_before[k], v) for k, v in v2_state_dict(m).items())
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    assert float(fc2.dynamic_bias.abs().sum()) == 0.0
    assert all(x == 0.0 for layers in current_bias(m).values() for x in layers)


# ---------------------------------------------------------------------------
# 5) dynamic bias balance, no softmax contamination, eval freeze, persistence
# ---------------------------------------------------------------------------
def test_dynamic_bias_balance_softmax_and_freeze():
    m = _tiny_v2("M2")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    torch.manual_seed(5)
    with torch.no_grad():
        fc2.expert_B.normal_(0.0, 0.05)
    B, T = 2, 10
    d = m.config.d_model
    ffn = m.config.encoder_ffn_dim
    h = torch.randn(B, T, d)
    z = torch.randn(B, T, ffn)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :7] = True
    mask[1, :4] = True
    N = int(mask.sum())
    fc2.holder["h"] = h.detach()
    routes = {}
    with v2_forward(valid_mask=mask, routes=routes):
        _ = fc2(z)
    C = routes["encoder.L0"]["C"]
    assert int(routes["encoder.L0"]["N"]) == N
    assert int(round(float(C.sum()))) == 2 * N
    assert float(fc2.dynamic_bias.abs().sum()) == 0.0, "eval/forward must not update bias"
    traj = apply_dynamic_bias(m, routes)
    b = fc2.dynamic_bias.cpu()
    assert abs(float(b.mean())) < 1e-7
    assert float(b.abs().max()) <= 0.0015 + 1e-9  # max |d - mean(d)| = 1.5
    assert traj["encoder.L0"] == [round(float(x), 8) for x in b]
    # mixing weights p must NOT contain dynamic_bias (only selection uses it)
    ctx = {"intervention": None}
    w0, g0, s0 = fc2._weights(h.float(), mask, ctx)
    with torch.no_grad():
        fc2.dynamic_bias.copy_(torch.tensor([10.0, -10.0, 0.0, 0.0]))
    w1, g1, s1 = fc2._weights(h.float(), mask, ctx)
    logits = fc2.router(h.float()).float()
    bias = fc2.dynamic_bias.float()
    top2 = torch.topk(logits + bias, k=2, dim=-1).indices
    assert set(top2.reshape(-1).tolist()) <= {0, 1, 2, 3}
    sel = torch.gather(logits, -1, top2)
    p2 = torch.softmax(sel, dim=-1)
    expected = torch.zeros_like(logits)
    expected.scatter_(-1, top2, p2)
    assert torch.allclose(w1, expected, atol=1e-7, rtol=0)
    # weights sum to 1 on every valid position
    assert torch.allclose(w1.sum(-1)[mask], torch.ones(N), atol=1e-6)
    # eval pass leaves bias untouched
    before = fc2.dynamic_bias.clone()
    with v2_forward(valid_mask=mask, routes=routes):
        _ = fc2(z)
    assert torch.equal(before, fc2.dynamic_bias)


def test_dynamic_bias_saved_in_ckpt_and_best(tmp_path):
    m = _tiny_v2("M2")
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    eng = E.EngineV2(m, opt, None, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                    "max_grad_norm": 1.0, "seed": 42}, device="cpu")

    def bp(step):
        return {"id": step}

    def lf(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss

    def ev():
        return {"val_ce_loss": 1.0}

    eng.run(1, bp, lf, ev, eval_steps=[1], ckpt_dir=tmp_path / "c")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    assert float(fc2.dynamic_bias.abs().sum()) > 0, "bias should be non-zero after 1 step"
    saved = fc2.dynamic_bias.clone()
    best_payload = torch.load(tmp_path / "c" / "best.pt", map_location="cpu", weights_only=False)
    assert any(k.endswith("dynamic_bias") for k in best_payload["model"])
    ck_payload = torch.load(tmp_path / "c" / "ckpt.pt", map_location="cpu", weights_only=False)
    assert any(k.endswith("dynamic_bias") for k in ck_payload["model"])
    m2 = _tiny_v2("M2")
    opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3)
    eng2 = E.EngineV2(m2, opt2, None, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                       "max_grad_norm": 1.0, "seed": 42}, device="cpu")
    assert eng2.load(tmp_path / "c") is True
    info = eng2.load_best(tmp_path / "c")
    fc2a = m2._v2_handle["encoder_fc2"]["encoder.L0"]
    assert torch.equal(saved, fc2a.dynamic_bias)
    fc2b = m2._v2_handle["encoder_fc2"]["encoder.L0"]
    assert torch.equal(saved, fc2b.dynamic_bias)
    assert info["loaded_best_step"] == info["best_step"] == 1
    m3 = _tiny_v2("M2")
    opt3 = torch.optim.AdamW([p for p in m3.parameters() if p.requires_grad], lr=1e-3)
    eng3 = E.EngineV2(m3, opt3, None, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                       "max_grad_norm": 1.0, "seed": 42}, device="cpu")
    assert eng3.load(tmp_path / "c") is True
    assert torch.equal(saved, m3._v2_handle["encoder_fc2"]["encoder.L0"].dynamic_bias)
    assert eng3.state.successful_steps == 1


# ---------------------------------------------------------------------------
# 6) gate interventions A/B/C/D
# ---------------------------------------------------------------------------
def test_gate_interventions_A_B_C_D():
    m = _tiny_v2("M3")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    torch.manual_seed(9)
    with torch.no_grad():
        fc2.expert_B.normal_(0.0, 0.1)
        fc2.gate.weight.normal_(0.0, 0.5)
        fc2.gate.bias.normal_(0.0, 0.2)
    B, T = 2, 12
    d = m.config.d_model
    ffn = m.config.encoder_ffn_dim
    h = torch.randn(B, T, d)
    z = torch.randn(B, T, ffn)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :9] = True
    mask[1, :5] = True
    fc2.holder["h"] = h.detach()
    h32 = h.float()

    outs = {}
    for mode in (None, "B", "C", "D"):
        with v2_forward(valid_mask=mask, intervention=mode):
            outs[mode] = fc2(z)
    # C: expert residual forced to 0 -> base + shared only
    import torch.nn.functional as F
    ref = fc2.base(z) + F.linear(F.linear(z, fc2.shared_A), fc2.shared_B) * fc2.shared_scale
    assert torch.allclose(outs["C"], ref, atol=1e-6, rtol=0)
    assert not torch.allclose(outs[None], outs["C"], atol=1e-6, rtol=0)
    # B: gate forced 0.5
    _, gB, _ = fc2._weights(h32, mask, {"intervention": "B"})
    assert torch.equal(gB, torch.full_like(gB, 0.5))
    # D: per-sentence half-length cyclic shift, marginal distribution preserved,
    # padding gate stays 0
    _, gA, _ = fc2._weights(h32, mask, {"intervention": None})
    _, gD, _ = fc2._weights(h32, mask, {"intervention": "D"})
    for b in range(B):
        L = int(mask[b].sum())
        assert torch.equal(gD[b, :L], torch.roll(gA[b, :L], L // 2, dims=0))
        assert torch.equal(torch.sort(gA[b, :L]).values, torch.sort(gD[b, :L]).values)
        if L < T:
            assert float(gD[b, L:].detach().abs().sum()) == 0.0
    assert torch.isfinite(outs["D"]).all()
    assert not torch.equal(outs["D"][mask], outs[None][mask])


# ---------------------------------------------------------------------------
# 7) M3 interrupt/resume consistency (engine + GradScaler + dynamic_bias)
# ---------------------------------------------------------------------------
def _resume_env():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    items = []
    g = torch.Generator().manual_seed(21)
    for i in range(4):
        items.append({"features": torch.randn(80, 3000, generator=g) * 0.4,
                      "labels": [1, 5, 6, 2], "sample_count": 12800 + i * 1600})
    return items


def _run_resume_flow(cont_dir, split_dir):
    items = _resume_env()

    def build():
        m = _tiny_v2("M3")
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        sched = V2.make_scheduler(opt, 4, 0.1)
        scaler = torch.amp.GradScaler("cpu")
        eng = E.EngineV2(m, opt, sched,
                         {"steps_per_epoch": 4, "early_stopping_patience": 99,
                          "max_grad_norm": 1.0, "seed": 42,
                          "max_consecutive_overflows": 3}, device="cpu", scaler=scaler)
        return m, eng

    def bp(step):
        return items

    def make_lf(m, eng):
        return V2.make_train_loss_fn(m, None, "cpu", "fp32", routable_engine=eng,
                                     micro_batch=4, grad_accum=1)

    def make_ev(m):
        def ev():
            with torch.no_grad():
                feats = torch.stack([it["features"] for it in items])
                labs = V2._pad_labels([it["labels"] for it in items])
                mask = valid_frame_mask_from_samples([it["sample_count"] for it in items])
                with v2_forward(valid_mask=mask):
                    loss = m(input_features=feats, labels=labs).loss
            return {"val_ce_loss": float(loss.item())}
        return ev

    # continuous 4 steps
    m_c, eng_c = build()
    res_c = eng_c.run(4, bp, make_lf(m_c, eng_c), make_ev(m_c), eval_steps=[2, 4],
                      ckpt_dir=cont_dir)
    # split: 2 steps then exit; fresh engine resumes from ckpt.pt for 2 more steps
    m_s, eng_s = build()
    hook_called = {"n": 0}

    def hook(step_idx, _eng):
        hook_called["n"] += 1
        if int(step_idx) >= 2:
            raise E.Interrupted("stop after step 2")
    eng_s.eval_hook = hook
    res_s1 = eng_s.run(2, bp, make_lf(m_s, eng_s), make_ev(m_s), eval_steps=[2],
                       ckpt_dir=split_dir)
    assert hook_called["n"] == 1 and res_s1["successful_steps"] == 2
    m_s2, eng_s2 = build()
    assert eng_s2.load(split_dir) is True
    assert eng_s2.state.successful_steps == 2
    res_s2 = eng_s2.run(4, bp, make_lf(m_s2, eng_s2), make_ev(m_s2), eval_steps=[4],
                        ckpt_dir=split_dir)
    return (m_c, eng_c, res_c), (m_s2, eng_s2, res_s2)


def test_m3_interrupt_resume_consistency(tmp_path):
    (m_c, eng_c, res_c), (m_s, eng_s, res_s) = _run_resume_flow(tmp_path / "cont",
                                                                   tmp_path / "split")
    sc, ss = eng_c.state, eng_s.state
    for k in ("attempted_steps", "successful_steps", "overflow_skips", "scaler_scale",
              "best_step", "best_val_loss", "eval_index", "consecutive_overflows"):
        assert getattr(sc, k) == getattr(ss, k), f"{k}: {getattr(sc, k)} != {getattr(ss, k)}"
    assert sc.attempted_steps == sc.successful_steps == 4 and sc.overflow_skips == 0
    assert sc.eval_history == ss.eval_history
    assert sc.bias_trajectory == ss.bias_trajectory and len(sc.bias_trajectory) == 4
    assert sc.scaler_scale == ss.scaler_scale is not None
    assert eng_c.scaler.state_dict() == eng_s.scaler.state_dict()
    assert eng_c.scheduler.state_dict() == eng_s.scheduler.state_dict()
    sd_c, sd_s = v2_state_dict(m_c), v2_state_dict(m_s)
    assert set(sd_c) == set(sd_s)
    for k in sd_c:
        assert torch.equal(sd_c[k], sd_s[k]), f"trainable tensor {k} differs after resume"
    fc_c = m_c._v2_handle["encoder_fc2"]["encoder.L0"]
    fc_s = m_s._v2_handle["encoder_fc2"]["encoder.L0"]
    assert torch.equal(fc_c.dynamic_bias, fc_s.dynamic_bias)
    assert float(fc_s.dynamic_bias.abs().sum()) > 0
    assert res_c["wall_seconds"] >= 0 and res_s["wall_seconds"] >= 0


# ---------------------------------------------------------------------------
# 8) P0-3 whitelist packager
# ---------------------------------------------------------------------------
def _pkg_mod():
    return _load_script("package_dataset_v2_t", "scripts/package_dataset_v2.py")


def _mini_manifest():
    rows = []
    for i in range(2):
        rows.append({"utt_id": f"SPK_901_B1_{i}", "spk_anon": "SPK_901", "block": "B1",
                     "prompt_id": f"P{i}", "mics": "5", "cohort": "dysarthric",
                     "severity_band": "mild", "word": "zulu"})
    rows.append({"utt_id": "SPK_902_B1_0", "spk_anon": "SPK_902", "block": "B1",
                 "prompt_id": "P0", "mics": "5", "cohort": "dysarthric",
                 "severity_band": "moderate", "word": "zulu"})
    rows.append({"utt_id": "SPK_903_B1_0", "spk_anon": "SPK_903", "block": "B1",
                 "prompt_id": "P0", "mics": "5", "cohort": "dysarthric",
                 "severity_band": "severe", "word": "zulu"})
    rows.append({"utt_id": "SPK_902_B2_0", "spk_anon": "SPK_902", "block": "B2",
                 "prompt_id": "P0", "mics": "5", "cohort": "dysarthric",
                 "severity_band": "moderate", "word": "zulu"})
    return {r["utt_id"]: r for r in rows}


def test_p03_whitelist_positive_and_isolation_negative():
    mod = _pkg_mod()
    m = _mini_manifest()
    roles = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}
    reserved = {("SPK_902", "B2")}
    exp = {"train": 2, "val": 1}
    b = mod.build_bundle(m, roles, reserved, "fold_05", exp)
    assert b["counts"] == {"train": 2, "val": 1, "test": 0, "block2_reserved": 0}
    assert mod.validate_bundle(b, reserved=reserved, expected=exp)["n_rows"] == 3
    text = json.dumps(b, ensure_ascii=False)
    assert '"word"' not in text and '"salt"' not in text and mod.REAL_ID_RE.search(text) is None
    # negative: test role leaks
    bad = copy.deepcopy(b)
    bad["rows"].append({"utt_id": "SPK_903_B1_0", "spk_anon": "SPK_903", "block": "B1",
                        "prompt_id": "P0", "role": "test", "severity_band": "severe",
                        "cohort": "dysarthric"})
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    # negative: Block-2 reserved row
    bad = copy.deepcopy(b)
    bad["rows"][1]["block"] = "B2"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    bad = copy.deepcopy(b)
    bad["rows"][1]["block"] = "B2"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=None, expected=exp)
    # negative: salt
    bad = copy.deepcopy(b)
    bad["salt"] = "deadbeef"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    # negative: real identity mapping
    bad = copy.deepcopy(b)
    bad["rows"][0]["spk_anon"] = "F" + "02"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    # negative: extra field (full manifest leak)
    bad = copy.deepcopy(b)
    bad["rows"][0]["word"] = "zulu"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    # negative: counts mismatch (full manifest / extra row)
    bad = copy.deepcopy(b)
    bad["rows"].append(copy.deepcopy(b["rows"][0]))
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp)
    # negative: expected counts wrong at build time
    with pytest.raises(mod.PackError):
        mod.build_bundle(m, roles, reserved, "fold_05", {"train": 99, "val": 1})


def test_p03_real_counts_fold05_fold08(tmp_path):
    mod = _pkg_mod()
    manifest = REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"
    if not manifest.exists():
        pytest.skip("local (untracked) manifest not present")
    folds = REPO / "experiments/exp_001_baseline/loso_15fold.csv"
    reserved_paths = [REPO / "experiments/exp_001_baseline/block2_split.csv",
                      REPO / "experiments/exp_001_baseline/block2_ctest_pbdsr2024.csv"]
    summary = mod.package(tmp_path / "out", manifest, folds, reserved_paths,
                          folds=["fold_05", "fold_08"])
    for fold in ("fold_05", "fold_08"):
        info = summary["folds"][fold]
        assert info["counts"]["train"] == 11695 and info["counts"]["val"] == 2040
        assert info["counts"]["test"] == 0 and info["counts"]["block2_reserved"] == 0
        bundle = json.loads(Path(info["file"]).read_text(encoding="utf-8"))
        assert len(bundle["rows"]) == 11695 + 2040
        assert mod.REAL_ID_RE.search(json.dumps(bundle, ensure_ascii=False)) is None


# ---------------------------------------------------------------------------
# 9) offline historical best.pt inspection (read-only) + config/spec locks
# ---------------------------------------------------------------------------
def test_offline_eval_readonly_functions(tmp_path):
    mod = _load_script("exp003_v2_offline_eval_t", "scripts/exp003_v2_offline_eval.py")
    payload = {
        "model": {"base.weight": torch.arange(6, dtype=torch.float32),
                  "lora_A": torch.ones(2, 3), "lora_B": torch.zeros(3, 2),
                  "encoder.layers.8.fc2.expert_A": torch.ones(4, 2, 3)},
        "state": {"attempted_steps": 5, "successful_steps": 4, "overflow_skips": 1,
                  "max_new_tokens": 64},
        "scaler": {"scale": 32768.0, "_growth_tracker": 4},
    }
    p = tmp_path / "best.pt"
    torch.save(payload, p)
    rep = mod.inspect_best_pt(p)
    assert rep["decode"]["max_new_tokens"] == 64 and rep["decode"]["locked_64"] is True
    assert rep["fp16_skip"]["consistent"] is True
    assert rep["slicing"]["lora_A"]["n_keys"] == 1
    d1 = rep["weights_digest"]
    rep2 = mod.inspect_best_pt(p)
    assert rep2["weights_digest"] == d1
    payload_bad = copy.deepcopy(payload)
    payload_bad["state"]["successful_steps"] = 3
    rep_bad = mod.fp16_skip_check(payload_bad)
    assert rep_bad["consistent"] is False
    assert mod.fp16_skip_check({"model": {}})["consistent"] is None
    payload_changed = copy.deepcopy(payload)
    payload_changed["model"]["lora_A"] = torch.full((2, 3), 2.0)
    assert mod.weights_digest(payload_changed["model"]) != mod.weights_digest(payload["model"])


def test_config_pinned_and_spec_locks():
    cfg, sha = V2.load_pinned_config(None)
    assert sha == V2.PINNED_CONFIG_SHA256 == V2.sha256_file(V2.CONFIG_PATH)
    assert int(cfg["training"]["max_new_tokens"]) == 64
    assert int(cfg["seed"]) == 42
    assert cfg["expected_trainable_params"] == EXPECTED_TRAINABLE
    gates = cfg["d2_gates"]
    for i in range(1, 10):
        assert f"D2-{i}" in gates
    assert "REMOVED" in gates["D2-6"].upper() or "取消" in gates["D2-6"]
    spec = (REPO / "experiments/exp_003_innovation/EXP003_SPEC_v2.0.md").read_text(encoding="utf-8")
    assert V2.PINNED_CONFIG_SHA256 in spec
    for i in range(1, 10):
        assert f"D2-{i}" in spec
    status = (REPO / "experiments/exp_003_innovation/EXP003_v0_STATUS.md").read_text(encoding="utf-8")
    assert "EARLY_STOPPED / INCOMPLETE 12 OF 14 / EXPLORATORY" in status
    with pytest.raises(SystemExit):
        V2.load_pinned_config(str(REPO / "experiments/exp_003_innovation/exp003_config.yaml"))


def test_synthetic_smoke_data_shapes_and_alignment():
    mod = _load_script("exp003_v2_smoke_t", "scripts/exp003_v2_smoke.py")
    tr, va = mod.build_synthetic(_StubTok(), seed=42)
    assert len(tr) == 16 and len(va) == 10
    assert len({it["sample_count"] for it in tr}) > 1
    lens = {len(it["labels"]) for it in tr + va}
    assert lens <= {2, 3, 4, 5, 6} and min(lens) >= 2
    for it in tr + va:
        assert it["features"].shape == (80, 3000)
        assert it["labels"][-1] == 2
    tr2, va2 = mod.build_synthetic(_StubTok(), seed=42)
    assert torch.equal(tr[0]["features"], tr2[0]["features"])
    assert tr[0]["labels"] == tr2[0]["labels"]
    sev = {it["severity"] for it in va}
    assert sev == {"mild", "moderate", "severe", "profound", "control"}


def test_engine_fp32_no_scaler_success_path():
    m = _tiny_v2("M1")
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    sched = V2.make_scheduler(opt, 2, 0.1)
    eng = E.EngineV2(m, opt, sched, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                     "max_grad_norm": 1.0, "seed": 42}, device="cpu")

    def bp(step):
        return {"id": step}

    def lf(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss

    def ev():
        return {"val_ce_loss": 0.5}

    res = eng.run(2, bp, lf, ev, eval_steps=[1, 2], ckpt_dir=None)
    st = eng.state
    assert st.successful_steps == 2 and st.attempted_steps == 2 and st.overflow_skips == 0
    assert sched.last_epoch == 2
    assert st.best_step == 1 and st.best_val_loss == 0.5
    assert res["steps_this_run"] == 2
    assert len(st.bias_trajectory) == 2


def test_precision_bf16_branch_and_fp32_router_gate():
    assert "bf16" in V2.PRECISIONS_V2
    assert V2.amp_dtype_for("bf16") is torch.bfloat16
    assert V2.amp_dtype_for("fp16") is torch.float16
    assert V2.amp_dtype_for("fp32") is None
    with pytest.raises(ValueError):
        V2.amp_dtype_for("int8")
    # bf16 uses autocast without GradScaler; fp16 keeps the scaler; fp32 neither
    assert V2.make_scaler("bf16", "cuda") is None
    assert V2.make_scaler("fp32", "cuda") is None
    assert isinstance(V2.make_scaler("fp16", "cpu"), torch.amp.GradScaler)
    smoke_src = (REPO / "scripts/exp003_v2_smoke.py").read_text(encoding="utf-8")
    assert "list(V2.PRECISIONS_V2)" in smoke_src
    # router/gate weighting remains FP32 even when the model runs bf16 autocast
    m = _tiny_v2("M3")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    h32 = torch.randn(1, 5, m.config.d_model, dtype=torch.float32)
    w, g, top2 = fc2._weights(h32, None, {"intervention": None})
    assert w.dtype == torch.float32 and g.dtype == torch.float32
    assert fc2.dynamic_bias.dtype == torch.float32
