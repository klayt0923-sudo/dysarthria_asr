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

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in seqs]


# ---------------------------------------------------------------------------
# 1) exact parameter assertions + shared init bitwise equality + step-0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["V0", "V1", "M1", "M2", "M3", "M4"])
def test_exact_trainable_params_meta_whisper_small(variant):
    m = _meta_whisper_small()
    A.inject_v2(m, variant, seed=42)
    n = A.assert_expected_params(m, variant)
    assert n == EXPECTED_TRAINABLE[variant]
    assert int(EXPECTED_TRAINABLE[variant]) == {
        "V0": 1769472, "V1": 3244032, "M1": 3256336, "M2": 3256336,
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
    for v in ("V0", "V1", "M1", "M2", "M3", "M4"):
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
    assert mod.validate_bundle(b, reserved=reserved, expected=exp,
                               fold_roles=roles, manifest=m)["n_rows"] == 3
    text = json.dumps(b, ensure_ascii=False)
    assert '"word"' not in text and '"salt"' not in text and mod.REAL_ID_RE.search(text) is None
    # negative: test role leaks
    bad = copy.deepcopy(b)
    bad["rows"].append({"utt_id": "SPK_903_B1_0", "spk_anon": "SPK_903", "block": "B1",
                        "prompt_id": "P0", "role": "test", "severity_band": "severe",
                        "cohort": "dysarthric"})
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
    # negative: Block-2 reserved row
    bad = copy.deepcopy(b)
    bad["rows"][1]["block"] = "B2"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
    bad = copy.deepcopy(b)
    bad["rows"][1]["block"] = "B2"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=None, expected=exp,
                            fold_roles=roles, manifest=m)
    # negative: salt
    bad = copy.deepcopy(b)
    bad["salt"] = "deadbeef"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
    # negative: real identity mapping
    bad = copy.deepcopy(b)
    bad["rows"][0]["spk_anon"] = "F" + "02"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
    # negative: extra field (full manifest leak)
    bad = copy.deepcopy(b)
    bad["rows"][0]["word"] = "zulu"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
    # negative: counts mismatch (full manifest / extra row)
    bad = copy.deepcopy(b)
    bad["rows"].append(copy.deepcopy(b["rows"][0]))
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, reserved=reserved, expected=exp,
                            fold_roles=roles, manifest=m)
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
    assert cfg["expected_trainable_params"] == {k: v for k, v in EXPECTED_TRAINABLE.items() if k != "V0"}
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


# ===========================================================================
# v2.0.1 R1-R6 tests (new)
# ===========================================================================
from src.models import exp003_adapters as LEGACY  # noqa: E402
from src.train import run_exp003_v2_d1 as D1  # noqa: E402


def _lora_targets(model):
    from src.models import exp003_adapters as L
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, L.LoRALinear):
            p = getattr(mod.dropout, "p", 0.0)
            out[name] = (int(mod.r), round(float(mod.scaling), 8), float(p))
    return out


def test_r1_baselines_via_legacy_v0_v1_no_expert_router_gate():
    for v, count in (("V0", 1769472), ("V1", 3244032)):
        m = _tiny_v2(v)
        h = m._v2_handle
        assert h["legacy"] is True
        names = [n for n, _ in m.named_parameters() if _.requires_grad]
        assert not any(("expert_A" in n or "expert_B" in n or ".router." in n
                        or ".gate." in n or "dynamic_bias" in n) for n in names), v
        assert not any("expert_" in k or "router" in k or "gate" in k for k in m.state_dict())
        assert h["encoder_fc2"] == {}
    # V1: every Enc/Dec FFN is a legacy LoRALinear r=8, alpha/r=2, dropout 0
    m1 = _tiny_v2("V1")
    for layer in list(m1.model.encoder.layers) + list(m1.model.decoder.layers):
        for sub in (layer.fc1, layer.fc2):
            assert isinstance(sub, LEGACY.LoRALinear)
            assert sub.r == 8 and abs(sub.scaling - 2.0) < 1e-9
            assert isinstance(sub.dropout, torch.nn.Identity)
    # V0: q/v only r=16 alpha/r=2 dropout=0.05; FFN untouched
    m0 = _tiny_v2("V0")
    for layer in list(m0.model.encoder.layers) + list(m0.model.decoder.layers):
        for attn in ([layer.self_attn] + ([layer.encoder_attn] if hasattr(layer, "encoder_attn") else [])):
            for nm in ("q_proj", "v_proj"):
                mod = getattr(attn, nm)
                assert isinstance(mod, LEGACY.LoRALinear)
                assert mod.r == 16 and abs(mod.scaling - 2.0) < 1e-9
                assert isinstance(mod.dropout, torch.nn.Dropout) and abs(mod.dropout.p - 0.05) < 1e-9
            for nm in ("k_proj", "out_proj"):
                assert isinstance(getattr(attn, nm), torch.nn.Linear)
        assert isinstance(layer.fc1, torch.nn.Linear) and isinstance(layer.fc2, torch.nn.Linear)


def test_r1_structural_equivalence_with_historical_inject_variant():
    for v in ("V0", "V1"):
        a = _tiny_model(seed=0)
        A.inject_v2(a, v, seed=42)
        b = _tiny_model(seed=0)
        LEGACY.inject_variant(b, v)
        ta, tb = _lora_targets(a), _lora_targets(b)
        assert set(ta) == set(tb), (v, sorted(set(ta) ^ set(tb))[:5])
        for k in ta:
            assert ta[k] == tb[k], (v, k, ta[k], tb[k])
        na = sum(p.numel() for p in a.parameters() if p.requires_grad)
        nb = sum(p.numel() for p in b.parameters() if p.requires_grad)
        assert na == nb


def test_r1_first_backward_all_lora_grads_not_none():
    feats, labels, _mask = _tiny_batch()
    for v in ("V0", "V1"):
        m = _tiny_v2(v)
        m.train()  # V0 dropout=0.05 must be active
        loss = m(input_features=feats, labels=labels).loss
        loss.backward()
        tr = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        assert tr, v
        assert all("lora_A" in n or "lora_B" in n for n, _ in tr)
        missing = [n for n, p in tr if p.grad is None]
        assert not missing, f"{v}: params not in graph: {missing[:4]}"
        assert any(float(p.grad.abs().sum()) > 0 for _, p in tr)


# ---------------------------------------------------------------------------
# R4: real bf16 autocast + non-finite gates + strict restore
# ---------------------------------------------------------------------------
def test_r4_real_autocast_bf16_router_gate_fp32():
    m = _tiny_v2("M3")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    with torch.no_grad():
        fc2.expert_B.normal_(0.0, 0.05)
        fc2.router.weight.normal_(0.0, 0.05)
        fc2.gate.weight.normal_(0.0, 0.05)
    h = torch.randn(2, 7, m.config.d_model, dtype=torch.float32)
    mask = torch.ones(2, 7, dtype=torch.bool)
    w_ref, g_ref, top_ref = fc2._weights(h, mask, {"intervention": None})
    assert w_ref.dtype == torch.float32 and g_ref.dtype == torch.float32
    assert fc2.dynamic_bias.dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        w_amp, g_amp, top_amp = fc2._weights(h, mask, {"intervention": None})
        logits_amp = fc2.router(h)
    # real autocast must not perturb the forced-FP32 router/gate maths
    assert torch.equal(w_amp, w_ref)
    assert torch.equal(g_amp, g_ref)
    assert torch.equal(top_amp, top_ref)
    assert w_amp.dtype == torch.float32 and g_amp.dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        fp32_out = A._fp32_eval(fc2.router, h)
    assert fp32_out.dtype == torch.float32


def test_r4_bf16_nonfinite_loss_grad_gates_and_atomic_failure(tmp_path):
    feats, labels, mask = _tiny_batch()
    # --- non-finite loss before backward (internal differentiable path) ---
    m = _tiny_v2("M1")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    sched = V2.make_scheduler(opt, 2, 0.1)
    eng = E.EngineV2(m, opt, sched, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                     "max_grad_norm": 1.0, "seed": 42},
                     device="cpu", meta={"precision": "bf16"})
    w0 = {k: v.clone() for k, v in v2_state_dict(m).items()}

    def loss_nan(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            l = m(input_features=feats, labels=labels).loss
        return l * float("nan")

    with pytest.raises(E.NonFiniteLossError):
        eng.run(1, lambda s: {"id": s}, loss_nan, lambda: {"val_ce_loss": 1.0},
                eval_steps=[1], ckpt_dir=tmp_path / "fail_loss")
    st = eng.state
    assert st.successful_steps == 0 and st.attempted_steps == 1
    assert eng.scheduler.last_epoch == 0
    assert all(torch.equal(w0[k], v) for k, v in v2_state_dict(m).items())
    assert all(x == 0.0 for layers in current_bias(m).values() for x in layers)
    fp = tmp_path / "fail_loss" / "failure.json"
    assert fp.exists()
    fj = json.loads(fp.read_text(encoding="utf-8"))
    assert fj["error_type"] == "NonFiniteLossError"
    assert fj["successful_steps"] == 0
    assert not (tmp_path / "fail_loss" / "failure.json.tmp").exists()
    fo = tmp_path / "fail_loss"

    # --- finite loss but infinite gradient (non-finite grad/norm gate) ---
    class _InfGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.shape = x.shape
            return (x * 0.0).sum()

        @staticmethod
        def backward(ctx, g):
            return torch.full(ctx.shape, float("inf"), dtype=torch.float32)

    m2 = _tiny_v2("M1")
    opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3)
    sched2 = V2.make_scheduler(opt2, 2, 0.1)
    eng2 = E.EngineV2(m2, opt2, sched2, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                         "max_grad_norm": 1.0, "seed": 42},
                      device="cpu", meta={"precision": "bf16"})
    fc2 = m2._v2_handle["encoder_fc2"]["encoder.L0"]
    w1 = {k: v.clone() for k, v in v2_state_dict(m2).items()}

    def loss_infgrad(batch):
        return _InfGrad.apply(fc2.expert_A)

    with pytest.raises(E.NonFiniteGradError):
        eng2.run(1, lambda s: {"id": s}, loss_infgrad, lambda: {"val_ce_loss": 1.0},
                 eval_steps=[1], ckpt_dir=tmp_path / "fail_grad")
    st2 = eng2.state
    assert st2.successful_steps == 0 and st2.attempted_steps == 1
    assert sched2.last_epoch == 0
    assert all(torch.equal(w1[k], v) for k, v in v2_state_dict(m2).items())
    assert all(x == 0.0 for layers in current_bias(m2).values() for x in layers)
    fj2 = json.loads((tmp_path / "fail_grad" / "failure.json").read_text(encoding="utf-8"))
    assert fj2["error_type"] == "NonFiniteGradError"


def _trained_engine(tmp_path, variant="M3", fold="fold_05", precision="bf16"):
    m = _tiny_v2(variant)
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    sched = V2.make_scheduler(opt, 2, 0.1)
    meta = {"variant": variant, "fold": fold, "seed": 42, "precision": precision,
            "config_sha256": "cfg-x", "base_sha256": "base-x"}
    eng = E.EngineV2(m, opt, sched, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                     "max_grad_norm": 1.0, "seed": 42, "fold": fold,
                                     "precision": precision, "config_sha256": "cfg-x",
                                     "base_sha256": "base-x"}, device="cpu", meta=meta)
    def bp(step):
        return {"id": step}
    def lf(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss
    eng.run(1, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1],
            ckpt_dir=tmp_path / "ckpt")
    return m, eng, meta


def _fresh_engine(variant="M3", fold="fold_05", precision="bf16"):
    m = _tiny_v2(variant)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    meta = {"variant": variant, "fold": fold, "seed": 42, "precision": precision,
            "config_sha256": "cfg-x", "base_sha256": "base-x"}
    eng = E.EngineV2(m, opt, None, {"steps_per_epoch": 2, "early_stopping_patience": 9,
                                    "max_grad_norm": 1.0, "seed": 42, "fold": fold,
                                    "precision": precision, "config_sha256": "cfg-x",
                                    "base_sha256": "base-x"}, device="cpu", meta=meta)
    return m, eng


def test_r4_strict_restore_negative_cases(tmp_path):
    _m, _eng, meta = _trained_engine(tmp_path / "case")
    cdir = tmp_path / "case" / "ckpt"
    # positive sanity first
    _mf, engf = _fresh_engine()
    assert engf.load(cdir) is True
    # 1) delete dynamic_bias key -> hard failure
    ck = torch.load(cdir / "ckpt.pt", map_location="cpu", weights_only=False)
    bad = json.loads(json.dumps({"meta": ck["meta"]}))
    ck2 = dict(ck)
    ck2["model"] = {k: v for k, v in ck["model"].items() if not k.endswith("dynamic_bias")}
    torch.save(ck2, tmp_path / "case" / "bad1.pt")
    m1, e1 = _fresh_engine()
    import shutil
    shutil.copy(tmp_path / "case" / "bad1.pt", cdir / "ckpt.pt")
    with pytest.raises(A.CheckpointMismatchError):
        e1.load(cdir)
    # restore good ckpt
    torch.save(ck, cdir / "ckpt.pt")
    # 2) delete one LoRA parameter -> hard failure
    ck3 = dict(ck)
    drop = next(k for k in ck["model"] if "lora_A" in k)
    ck3["model"] = {k: v for k, v in ck["model"].items() if k != drop}
    torch.save(ck3, cdir / "ckpt.pt")
    m2, e2 = _fresh_engine()
    with pytest.raises(A.CheckpointMismatchError):
        e2.load(cdir)
    torch.save(ck, cdir / "ckpt.pt")
    # 3) M4 checkpoint loaded into M3 engine -> hard failure (metadata variant)
    m4, e4, _meta4 = _trained_engine(tmp_path / "case_m4", variant="M4")
    m3b, e3b = _fresh_engine("M3")
    with pytest.raises(A.CheckpointMismatchError):
        e3b.load(tmp_path / "case_m4" / "ckpt")
    # 4) non-finite state tensor / shape mismatch -> hard failure
    ck4 = dict(ck)
    k0 = next(iter(ck["model"]))
    nonfin = dict(ck["model"])
    nonfin[k0] = nonfin[k0].clone()
    nonfin[k0].view(-1)[0] = float("nan")
    ck4["model"] = nonfin
    torch.save(ck4, cdir / "ckpt.pt")
    m5, e5 = _fresh_engine()
    with pytest.raises(A.CheckpointMismatchError):
        e5.load(cdir)
    torch.save(ck, cdir / "ckpt.pt")
    # 5) best.pt missing dynamic_bias -> load_best hard failure
    best = torch.load(cdir / "best.pt", map_location="cpu", weights_only=False)
    best["model"] = {k: v for k, v in best["model"].items() if not k.endswith("dynamic_bias")}
    torch.save(best, cdir / "best.pt")
    m6, e6 = _fresh_engine()
    assert e6.load(cdir) is True
    with pytest.raises(A.CheckpointMismatchError):
        e6.load_best(cdir)


# ---------------------------------------------------------------------------
# R2: production entry simulation (12-unit plan, idempotent skip, budget hard cap)
# ---------------------------------------------------------------------------
def test_r2_mode_isolation_config_and_pinned_sha():
    assert D1.mode_plan("smoke") == ["smoke_only"]
    assert D1.mode_plan("d1") == ["d1_plan"]
    cfg, sha = D1.load_pinned_config(None)
    assert sha == D1.PINNED_CONFIG_SHA256 == D1.sha256_file(D1.CONFIG_PATH)
    assert cfg["d1_v2_units"] == 12 and cfg["budget_seconds"] == 108000
    assert cfg["d1_v2_budget_gpu_hours"] == 30
    assert [f"D2-{i}" for i in range(1, 10)] == sorted(cfg["d2_gates"], key=lambda x: int(x.split("-")[1]))
    assert [f"E2-{i}" for i in range(1, 10)] == sorted(cfg["e2_gates"], key=lambda x: int(x.split("-")[1]))
    # old v2.0 config must remain byte-identical (frozen)
    old_sha = D1.sha256_file(REPO / "experiments/exp_003_innovation/exp003_v2_config.yaml")
    assert old_sha == "8f5256a23134eba57c8dcce2a2bf47013525a24afc8e73388620ed7d155c5f28"
    old_spec = (REPO / "experiments/exp_003_innovation/EXP003_SPEC_v2.0.md").read_text(encoding="utf-8")
    assert "纯负资产" in old_spec  # v2.0 frozen text preserved
    new_spec = (REPO / "experiments/exp_003_innovation/EXP003_SPEC_v2.0.1.md").read_text(encoding="utf-8")
    assert D1.PINNED_CONFIG_SHA256 in new_spec
    for tok in ("0.5950", "1.00 pp", "0.50 pp", "M3 相对 M4"):
        assert tok in new_spec
    with pytest.raises(D1.EntryError):
        D1.load_pinned_config(str(REPO / "experiments/exp_003_innovation/exp003_v2_config.yaml"))


def _fake_executor(clock, elapsed=10.0, interrupt_at=None, counter=None):
    def ex(fold, variant, *, out_dir, ledgers, **kw):
        if counter is not None:
            counter["n"] += 1
            if interrupt_at is not None and counter["n"] == interrupt_at:
                clock[0] += 5.0
                raise KeyboardInterrupt("simulated interruption")
        clock[0] += elapsed
        ud = Path(out_dir) / "units" / f"{fold}__{variant}"
        ud.mkdir(parents=True, exist_ok=True)
        rp = ud / "d1_report.json"
        rp.write_text(json.dumps({"unit": f"{fold}|{variant}"}), encoding="utf-8")
        return {"fold": fold, "variant": variant, "elapsed_s": elapsed,
                "report_path": str(rp), "report_sha256": "r" * 64,
                "ckpt_sha256": "c" * 64, "best_sha256": "b" * 64,
                "config_sha256": D1.PINNED_CONFIG_SHA256, "base_sha256": D1.BASE_MODEL_SHA,
                "data_slice_sha256": "d" * 64, "code_sha256": "e" * 64,
                "best_step": 10, "final_step": 11}
    return ex


def test_r2_full_12_unit_plan_idempotent_skip(tmp_path):
    clock = [0.0]
    ex = _fake_executor(clock, elapsed=10.0)
    s1 = D1.run_d1_plan(tmp_path / "p", execute_unit_fn=ex, budget_cap_seconds=1000.0,
                        clock=lambda: clock[0])
    assert s1["plan_units"] == 12
    assert [r["unit_id"] for r in s1["results"]] == [
        f"{f}|{v}" for f in ("fold_05", "fold_08") for v in ("V0", "V1", "M1", "M2", "M3", "M4")]
    assert s1["status"] == "COMPLETED" and s1["completed_units"] == 12
    assert s1["charged_seconds"] == 120.0
    lines = (tmp_path / "p" / "completion_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12
    # second run: every unit skipped idempotently, no extra charge
    clock2 = [0.0]
    ex2 = _fake_executor(clock2, elapsed=10.0)
    s2 = D1.run_d1_plan(tmp_path / "p", execute_unit_fn=ex2, budget_cap_seconds=1000.0,
                        clock=lambda: clock2[0])
    assert all(r["status"] == "skipped_done" for r in s2["results"])
    assert s2["charged_seconds"] == 120.0
    assert clock2[0] == 0.0


def test_r2_interrupt_resume_skips_completed_units(tmp_path):
    clock = [0.0]
    cnt = {"n": 0}
    ex1 = _fake_executor(clock, elapsed=10.0, interrupt_at=3, counter=cnt)
    s1 = D1.run_d1_plan(tmp_path / "q", execute_unit_fn=ex1, budget_cap_seconds=1000.0,
                        clock=lambda: clock[0])
    assert s1["status"] == "STOPPED" and s1["stopped_reason"] == "interrupted"
    assert s1["completed_units"] == 2
    assert s1["charged_seconds"] == 25.0  # 2 x 10 + interrupted 5
    # resume: first two skipped, interrupted unit retried, all 12 done
    cnt2 = {"n": 0}
    ex2 = _fake_executor(clock, elapsed=10.0, counter=cnt2)
    s2 = D1.run_d1_plan(tmp_path / "q", execute_unit_fn=ex2, budget_cap_seconds=1000.0,
                        clock=lambda: clock[0])
    assert s2["status"] == "COMPLETED" and s2["completed_units"] == 12
    statuses = {r["unit_id"]: r["status"] for r in s2["results"]}
    assert statuses["fold_05|V0"] == "skipped_done"
    assert statuses["fold_05|V1"] == "skipped_done"
    assert cnt2["n"] == 10
    assert s2["charged_seconds"] == 25.0 + 100.0


def test_r2_budget_hard_cap_abort(tmp_path):
    clock = [0.0]
    ex = _fake_executor(clock, elapsed=10.0)
    s = D1.run_d1_plan(tmp_path / "b", execute_unit_fn=ex, budget_cap_seconds=25.0,
                       clock=lambda: clock[0])
    assert s["status"] == "STOPPED" and s["stopped_reason"] == "budget_exceeded"
    assert s["completed_units"] == 2
    assert s["charged_seconds"] == 25.0 and s["cap_seconds"] == 25.0
    assert s["budget_overrun"] is True
    assert any(f.get("status") == "completed_but_budget_exceeded"
               for f in s["recent_failures"])
    # rerun with zero remaining: stops immediately, nothing new is executed
    clock2 = [0.0]
    cnt = {"n": 0}
    ex2 = _fake_executor(clock2, elapsed=10.0, counter=cnt)
    s2 = D1.run_d1_plan(tmp_path / "b", execute_unit_fn=ex2, budget_cap_seconds=25.0,
                        clock=lambda: clock2[0])
    assert s2["status"] == "STOPPED" and s2["stopped_reason"] == "budget_exhausted"
    assert s2["completed_units"] == 2 and cnt["n"] == 0
    assert s2["charged_seconds"] == 25.0


def test_r2_microbatch_immediate_backward_and_eval_alignment(tmp_path):
    # --- per-micro-batch immediate backward ---
    m = _tiny_v2("M1")
    g = torch.Generator().manual_seed(5)
    items = [{"utt_id": f"T{i}", "features": torch.randn(80, 3000, generator=g) * 0.3,
              "labels": [1, 5, 6, 2], "sample_count": 16000} for i in range(8)]

    class _Eng:
        scaler = None
        routes = {}

    lf = V2.make_train_loss_fn(m, None, "cpu", "fp32", routable_engine=_Eng(),
                               micro_batch=4, grad_accum=4)
    loss = lf(items)
    assert loss.requires_grad is False
    tr = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    assert all(p.grad is not None for _, p in tr), "immediate backward must touch all LoRA params"
    assert any(float(p.grad.abs().sum()) > 0 for _, p in tr)
    assert torch.isfinite(loss)

    # --- evaluate_v2 restores train mode, strips hypotheses, restricts fields ---
    val_items = [
        {"utt_id": "V1", "speaker": "SPK_901", "severity": "mild", "cohort": "dysarthric",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
        {"utt_id": "V2", "speaker": "SPK_905", "severity": "control", "cohort": "control",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
    ]
    m.train()
    ev = V2.evaluate_v2(m, val_items, _StubTok(), "cpu", collect_stats=True,
                        max_new_tokens=2, generate_batch=2)
    assert m.training is True, "evaluate_v2 must restore train mode"
    dumped = json.dumps(ev)
    assert "hypotheses" not in dumped
    for spk, rec in ev["per_speaker_wer"].items():
        assert set(rec.keys()) == {"spk_anon", "edits", "ref_words", "wer", "utterance_count"}
        assert rec["spk_anon"] == spk
    assert "per_speaker_raw" not in dumped and "hyp" not in dumped.lower().replace("hypotheses", "")
    # strict alignment helper (no silent zip truncation)
    assert V2.assert_prediction_alignment(["a", "b"], ["a", "b"]) is True
    with pytest.raises(V2.EvalAlignmentError):
        V2.assert_prediction_alignment(["a", "b"], ["a"])
    with pytest.raises(V2.EvalAlignmentError):
        V2.assert_prediction_alignment(["a", "b"], ["a", "c"])
    with pytest.raises(V2.EvalAlignmentError):
        V2.assert_prediction_alignment(["a", "a"], ["a", "a"])
    bad_items = [dict(val_items[0])]
    del bad_items[0]["utt_id"]
    with pytest.raises(V2.EvalAlignmentError):
        V2.evaluate_v2(m, bad_items, _StubTok(), "cpu", collect_stats=False, max_new_tokens=1)

    # --- V0 dropout option protected: train mode restored after eval ---
    m0 = _tiny_v2("V0")
    m0.train()
    ev0 = V2.evaluate_v2(m0, val_items, _StubTok(), "cpu", collect_stats=False,
                         max_new_tokens=1, generate_batch=2)
    assert m0.training is True

    # --- engine asserts evaluate_v2 restored train mode ---
    m1 = _tiny_v2("M1")
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=1e-3)
    eng = E.EngineV2(m1, opt, None, {"steps_per_epoch": 1, "early_stopping_patience": 9,
                                     "max_grad_norm": 1.0, "seed": 42}, device="cpu")

    def bp(step):
        return {"id": step}

    def lf2(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m1(input_features=feats, labels=labels).loss

    def bad_eval():
        m1.eval()  # intentionally forgets to restore train mode
        return {"val_ce_loss": 1.0}

    with pytest.raises(AssertionError):
        eng.run(1, bp, lf2, bad_eval, eval_steps=[1], ckpt_dir=None)


def test_r2_whitelist_preaudio_gate_and_sha(tmp_path):
    mod = _pkg_mod()
    m = _mini_manifest()
    roles = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}
    reserved = {("SPK_902", "B2")}
    exp = {"train": 2, "val": 1}
    b = mod.build_bundle(m, roles, reserved, "fold_05", exp)
    calls = {"feat": 0}

    def base_feats(u):
        calls["feat"] += 1
        return u

    view = D1.AuditedAudioView(b, m, roles, "fold_05", reserved,
                               base_feats, lambda u: 100)
    assert view.features("SPK_901_B1_0") == "SPK_901_B1_0"
    assert calls["feat"] == 1
    # test-speaker utterance is rejected BEFORE audio is opened
    bad_row = {"utt_id": "SPK_903_B1_0", "spk_anon": "SPK_903", "block": "B1",
               "prompt_id": "P0", "role": "train", "severity_band": "severe",
               "cohort": "dysarthric"}
    bad_bundle = {"rows": [bad_row]}
    view2 = D1.AuditedAudioView(bad_bundle, m, roles, "fold_05", reserved,
                                base_feats, lambda u: 100)
    before = calls["feat"]
    with pytest.raises(D1.PKG.PackError):
        view2.features("SPK_903_B1_0")
    assert calls["feat"] == before  # no audio opened for a rejected utterance
    # bundle file SHA256 is checked BEFORE parsing / audio
    p = tmp_path / "bundle.json"
    p.write_text(json.dumps(b), encoding="utf-8")
    good_sha = mod._sha256_file(p)
    with pytest.raises(mod.PackError):
        mod.verify_bundle_file(p, "0" * 64, roles, m, reserved=reserved, expected=exp)
    got = mod.verify_bundle_file(p, good_sha, roles, m, reserved=reserved, expected=exp)
    assert got["_bundle_sha256"] == good_sha


def test_r3_four_new_negative_isolation_cases(tmp_path):
    mod = _pkg_mod()
    m = _mini_manifest()
    roles = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}
    reserved = {("SPK_902", "B2")}
    exp = {"train": 2, "val": 1}
    b = mod.build_bundle(m, roles, reserved, "fold_05", exp)
    kwargs = dict(reserved=reserved, expected=exp, fold_roles=roles, manifest=m)
    # (1) total count unchanged, but a duplicate row replaces an existing record
    bad = copy.deepcopy(b)
    bad["rows"][1] = copy.deepcopy(bad["rows"][0])
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, **kwargs)
    # (2) test speaker pseudo-labelled as train (counts kept identical)
    bad = copy.deepcopy(b)
    bad["rows"][0] = {"utt_id": "SPK_903_B1_0", "spk_anon": "SPK_903", "block": "B1",
                      "prompt_id": "P0", "role": "train", "severity_band": "severe",
                      "cohort": "dysarthric"}
    assert bad["counts"]["train"] == 2 and bad["counts"]["val"] == 1
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, **kwargs)
    # (3) unknown block B9
    bad = copy.deepcopy(b)
    bad["rows"][0]["block"] = "B9"
    with pytest.raises(mod.PackError):
        mod.validate_bundle(bad, **kwargs)
    # (4) duplicate fold-role records: train overriding an earlier test record
    csv_path = tmp_path / "folds_dup.csv"
    csv_path.write_text(
        "fold_id,spk_anon,role,severity_band\n"
        "fold_05,SPK_901,test,mild\n"
        "fold_05,SPK_901,train,mild\n", encoding="utf-8")
    with pytest.raises(mod.PackError):
        mod.load_fold_roles(csv_path)


# ---------------------------------------------------------------------------
# R6: routing four fields + M4 diagnostic flags + collapse detector
# ---------------------------------------------------------------------------
def test_r6_summarize_stats_fields_and_m4_diagnostic_flags():
    from src.models.exp003_v2_adapters import (detect_router_collapse, summarize_stats)
    B, T = 2, 8
    mask = torch.ones(B, T, dtype=torch.bool)
    for variant in ("M1", "M3", "M4"):
        m = _tiny_v2(variant)
        fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
        torch.manual_seed(3)
        with torch.no_grad():
            fc2.expert_B.normal_(0.0, 0.05)
            if variant in ("M3", "M4"):
                fc2.gate.weight.normal_(0.0, 0.3)
        h = torch.randn(B, T, m.config.d_model)
        z = torch.randn(B, T, m.config.encoder_ffn_dim)
        fc2.holder["h"] = h.detach()
        stats = {}
        with v2_forward(valid_mask=mask, stats=stats):
            fc2(z)
        summ = summarize_stats(stats)["encoder.L0"]
        for k in ("expert_load", "expert_slot_share", "mean_expert_weight",
                  "effective_expert_weight", "top2_selection_rate", "gate_mean",
                  "gate_std", "gate_p05", "gate_median", "gate_p95",
                  "expert_residual_norm", "expert_output_cosine", "combo_distribution"):
            assert k in summ, (variant, k)
        assert abs(sum(summ["expert_load"]) - 2.0) < 1e-5
        assert abs(sum(summ["expert_slot_share"]) - 1.0) < 1e-5
        assert abs(sum(summ["mean_expert_weight"]) - 1.0) < 1e-4
        if variant == "M4":
            assert summ["dense_activation_rate"] == 1.0
            assert summ["top2_diagnostic_only"] is True
            assert summ["collapse_metric_excluded_from_top2"] is True
            assert summ["collapse_metric"] == "dense_mean_expert_weight"
            # M4 skew in top2 counts alone must NOT trigger collapse
            fake = {"encoder.L0": dict(summ)}
            fake["encoder.L0"]["expert_load"] = [2.0, 0.0, 0.0, 0.0]
            fake["encoder.L0"]["mean_expert_weight"] = [0.25, 0.25, 0.25, 0.25]
            assert detect_router_collapse("M4", fake) == []
            fake["encoder.L0"]["mean_expert_weight"] = [0.95, 0.02, 0.02, 0.01]
            assert any("dense_collapse" in f for f in detect_router_collapse("M4", fake))
        else:
            assert summ["top2_diagnostic_only"] is False
            assert summ["collapse_metric_excluded_from_top2"] is False
            fake = {"encoder.L0": dict(summ)}
            fake["encoder.L0"]["expert_load"] = [2.0, 0.0, 0.0, 0.0]
            assert any("sparse_collapse" in f for f in detect_router_collapse("M1", fake))
            assert any("dead_expert" in f for f in detect_router_collapse("M1", fake))
    # effective weight includes the gate (M1/M2 fixed g=0.5 -> sum ~0.5)
    m = _tiny_v2("M1")
    fc2 = m._v2_handle["encoder_fc2"]["encoder.L0"]
    h = torch.randn(2, 6, m.config.d_model)
    z = torch.randn(2, 6, m.config.encoder_ffn_dim)
    fc2.holder["h"] = h.detach()
    stats = {}
    with v2_forward(valid_mask=torch.ones(2, 6, dtype=torch.bool), stats=stats):
        fc2(z)
    s1 = summarize_stats(stats)["encoder.L0"]
    assert abs(sum(s1["effective_expert_weight"]) - 0.5) < 1e-4


def test_r2_soft_session_stop_and_exit_code(tmp_path):
    clock = [0.0]

    def ex(fold, variant, *, out_dir, ledgers, **kw):
        clock[0] += 12.0
        if f"{fold}|{variant}" == "fold_05|V1":
            raise D1.SessionSoftStop(elapsed=12.0, saved_steps=100, total_steps=7310)
        ud = Path(out_dir) / "units" / f"{fold}__{variant}"
        ud.mkdir(parents=True, exist_ok=True)
        rp = ud / "d1_report.json"
        rp.write_text("{}", encoding="utf-8")
        return {"fold": fold, "variant": variant, "elapsed_s": 12.0,
                "report_path": str(rp), "report_sha256": "r" * 64,
                "ckpt_sha256": "c" * 64, "best_sha256": "b" * 64,
                "config_sha256": D1.PINNED_CONFIG_SHA256, "base_sha256": D1.BASE_MODEL_SHA,
                "data_slice_sha256": "d" * 64, "code_sha256": "e" * 64,
                "best_step": 1, "final_step": 2}

    s = D1.run_d1_plan(tmp_path / "ss", execute_unit_fn=ex, budget_cap_seconds=1000.0,
                       clock=lambda: clock[0])
    assert s["status"] == "STOPPED" and s["stopped_reason"] == "session_soft_stop"
    assert s["completed_units"] == 1
    assert D1.exit_code_for_summary(s) == 0
    assert any(f.get("status") == "soft_stopped" and f.get("saved_steps") == 100
               for f in s["recent_failures"])
    assert D1.exit_code_for_summary({"status": "STOPPED", "stopped_reason": "budget_exceeded"}) == 2
    assert D1.exit_code_for_summary({"status": "COMPLETED"}) == 0
    clock2 = [0.0]

    def ex2(fold, variant, *, out_dir, ledgers, **kw):
        clock2[0] += 12.0
        ud = Path(out_dir) / "units" / f"{fold}__{variant}"
        ud.mkdir(parents=True, exist_ok=True)
        rp = ud / "d1_report.json"
        rp.write_text("{}", encoding="utf-8")
        return {"fold": fold, "variant": variant, "elapsed_s": 12.0,
                "report_path": str(rp), "report_sha256": "r" * 64,
                "ckpt_sha256": "c" * 64, "best_sha256": "b" * 64,
                "config_sha256": D1.PINNED_CONFIG_SHA256, "base_sha256": D1.BASE_MODEL_SHA,
                "data_slice_sha256": "d" * 64, "code_sha256": "e" * 64,
                "best_step": 1, "final_step": 2}

    s2 = D1.run_d1_plan(tmp_path / "ss", execute_unit_fn=ex2, budget_cap_seconds=1000.0,
                        clock=lambda: clock2[0])
    assert s2["status"] == "COMPLETED" and s2["completed_units"] == 12
    assert any(r["unit_id"] == "fold_05|V0" and r["status"] == "skipped_done"
               for r in s2["results"])


def test_r2_val_ce_only_selector_restores_train_mode():
    m = _tiny_v2("V1")
    g = torch.Generator().manual_seed(9)
    items = [
        {"utt_id": "V1", "speaker": "SPK_901", "severity": "mild", "cohort": "dysarthric",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one"},
        {"utt_id": "V2", "speaker": "SPK_905", "severity": "control", "cohort": "control",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one"},
    ]
    m.train()
    ev = V2.evaluate_val_ce(m, items, "cpu", max_batch=2)
    assert m.training is True
    assert set(ev.keys()) == {"val_ce_loss", "n_utterances"}
    assert math.isfinite(ev["val_ce_loss"]) and ev["n_utterances"] == 2
    m.eval()
    ev2 = V2.evaluate_val_ce(m, items, "cpu", max_batch=2)
    assert m.training is False, "eval mode preserved when it was eval before"


def test_r2_collapse_keeps_full_report_and_interventions(tmp_path):
    m = _tiny_v2("M3")
    # force gate degradation (g -> ~0.95) so detect_router_collapse flags it
    for fc2 in m._v2_handle["encoder_fc2"].values():
        with torch.no_grad():
            fc2.gate.bias.fill_(10.0)
    g = torch.Generator().manual_seed(13)
    val_items = [
        {"utt_id": "V1", "speaker": "SPK_901", "severity": "mild", "cohort": "dysarthric",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
        {"utt_id": "V2", "speaker": "SPK_905", "severity": "control", "cohort": "control",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
    ]
    udir = tmp_path / "unit"
    udir.mkdir()
    report, rpath = D1.finalize_and_write_report(
        m, "M3", val_items, _StubTok(), "cpu", udir,
        {"unit_id": "fold_05|M3", "fold": "fold_05", "variant": "M3",
         "steps": {"total_steps": 4, "successful_steps": 4}})
    assert rpath.exists() and rpath.name == "d1_report.json"
    assert report["collapsed"] is True
    assert any("gate_degradation" in f for f in report["collapse_flags"])
    assert set(report["interventions"].keys()) == {"A", "B", "C", "D"}
    for mode, ev in report["interventions"].items():
        assert "val_ce_loss" in ev and "per_speaker_wer" in ev and "per_severity_wer" in ev
    assert report["val"]["val_patient_macro_wer"] is not None
    assert report["val"]["val_control_macro_wer"] is not None
    assert "hypotheses" not in json.dumps(report)
    saved = json.loads(rpath.read_text(encoding="utf-8"))
    assert saved["collapsed"] is True and saved["collapse_flags"]
    # M1-style sparse collapse also does NOT throw before report
    m1 = _tiny_v2("M1")
    rep1, path1 = D1.finalize_and_write_report(
        m1, "M1", val_items, _StubTok(), "cpu", tmp_path / "unit_m1",
        {"unit_id": "fold_05|M1", "fold": "fold_05", "variant": "M1",
         "steps": {"successful_steps": 4, "total_steps": 4}})
    assert path1.exists() and "collapsed" in rep1
    # orchestrator summary records collapsed units without failing the plan
    clock = [0.0]

    def ex(fold, variant, *, out_dir, ledgers, **kw):
        clock[0] += 5.0
        ud = Path(out_dir) / "units" / f"{fold}__{variant}"
        ud.mkdir(parents=True, exist_ok=True)
        rp = ud / "d1_report.json"
        rp.write_text("{}", encoding="utf-8")
        return {"fold": fold, "variant": variant, "elapsed_s": 5.0,
                "report_path": str(rp), "report_sha256": "r" * 64,
                "ckpt_sha256": "c" * 64, "best_sha256": "b" * 64,
                "config_sha256": D1.PINNED_CONFIG_SHA256, "base_sha256": D1.BASE_MODEL_SHA,
                "data_slice_sha256": "d" * 64, "code_sha256": "e" * 64,
                "best_step": 1, "final_step": 2,
                "collapsed": (variant == "V1"),
                "collapse_flags": ["encoder.L8:sparse_collapse"] if variant == "V1" else []}

    s = D1.run_d1_plan(tmp_path / "plan", execute_unit_fn=ex, budget_cap_seconds=1000.0,
                       clock=lambda: clock[0])
    assert s["status"] == "COMPLETED" and s["completed_units"] == 12
    assert s["collapsed_units"] == ["fold_05|V1", "fold_08|V1"]


def test_r2_deterministic_epoch_shuffle_and_resume_reproducible():
    ids = [f"SPK_{i // 16:03d}_B1_C{i % 16}" for i in range(64)]
    o0a = D1.epoch_order(ids, 42, 0)
    o0b = D1.epoch_order(ids, 42, 0)
    assert o0a == o0b, "same (seed, epoch) must give identical order"
    assert sorted(o0a) == sorted(ids), "shuffle must preserve the id multiset"
    assert o0a != ids, "shuffle must not equal the speaker-clustered sorted order"
    o1 = D1.epoch_order(ids, 42, 1)
    assert o1 != o0a and sorted(o1) == sorted(ids), "each epoch gets an independent order"
    assert D1.epoch_order(ids, 43, 0) != o0a, "seed changes the order"
    # removed speaker clustering: sorted ids are 4 pure speaker blocks; shuffle mixes them
    first_batch = D1.train_batch_ids(ids, 42, 1, 4, 16)
    assert len({u.split("_")[0] + "_" + u.split("_")[1] for u in first_batch}) > 1
    assert first_batch == list(o0a[:16]), "step 1 = epoch 0 batch 0"
    # epoch boundary uses the new epoch's independent order
    assert D1.train_batch_ids(ids, 42, 5, 4, 16) == list(o1[:16])
    # deterministic across repeated calls (resume reproducibility at any step)
    assert D1.train_batch_ids(ids, 42, 7, 4, 16) == D1.train_batch_ids(ids, 42, 7, 4, 16)
    # full coverage of every id exactly once across an epoch's batches
    seen = []
    for step in range(1, 5):
        seen.extend(D1.train_batch_ids(ids, 42, step, 4, 16))
    assert sorted(seen) == sorted(ids)
    # epoch 0 vs epoch 1 differ at the same within-epoch offset (step 2 vs step 6)
    assert D1.train_batch_ids(ids, 42, 2, 4, 16) != D1.train_batch_ids(ids, 42, 6, 4, 16)


def test_r2_last_batch_no_wrap_and_code_meta_binding(tmp_path):
    ids = [f"SPK_{i // 16:03d}_B1_C{i}" for i in range(40)]
    batches = [D1.train_batch_ids(ids, 42, st, 3, 16) for st in (1, 2, 3)]
    assert [len(b) for b in batches] == [16, 16, 8]
    assert batches[2] == D1.epoch_order(ids, 42, 0)[32:40], "last batch keeps real remainder"
    flat = batches[0] + batches[1] + batches[2]
    assert sorted(flat) == sorted(ids) and len(set(flat)) == len(ids)
    assert "src/models/exp003_pfga.py" in D1.CODE_FILES
    assert D1.SHUFFLE_POLICY == "deterministic_per_seed_epoch_v1"
    src = Path(D1.__file__).read_text(encoding="utf-8")
    assert "soft session stop after val-ce eval" not in src
    # metadata binding: code_sha256 / data_slice_sha256 / shuffle_policy strict check
    m = _tiny_v2("M1")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    meta = {"variant": "M1", "fold": "fold_05", "seed": 42, "precision": "bf16",
            "config_sha256": "cfg", "base_sha256": "base",
            "code_sha256": "code1", "data_slice_sha256": "slice1",
            "shuffle_policy": "deterministic_per_seed_epoch_v1"}
    cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
           "seed": 42, "fold": "fold_05", "precision": "bf16",
           "config_sha256": "cfg", "base_sha256": "base"}
    E.EngineV2(m, opt, None, dict(cfg), device="cpu", meta=dict(meta)).save(tmp_path / "c")
    m2 = _tiny_v2("M1")
    opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3)
    assert E.EngineV2(m2, opt2, None, dict(cfg), device="cpu", meta=dict(meta)).load(tmp_path / "c") is True
    for key in ("code_sha256", "data_slice_sha256", "shuffle_policy"):
        bad = dict(meta)
        bad[key] = "CHANGED"
        m3 = _tiny_v2("M1")
        opt3 = torch.optim.AdamW([p for p in m3.parameters() if p.requires_grad], lr=1e-3)
        eng3 = E.EngineV2(m3, opt3, None, dict(cfg), device="cpu", meta=bad)
        with pytest.raises(A.CheckpointMismatchError):
            eng3.load(tmp_path / "c")


def test_engine_resume_already_early_stopped_runs_zero_steps(tmp_path):
    m = _tiny_v2("M1")
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    cfg = {"steps_per_epoch": 2, "early_stopping_patience": 1, "max_grad_norm": 1.0,
           "seed": 42}
    eng = E.EngineV2(m, opt, None, dict(cfg), device="cpu")

    def bp(step):
        return {"id": step}

    def lf(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss

    res = eng.run(2, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1, 2],
                  ckpt_dir=tmp_path / "es")
    assert res["successful_steps"] == 2
    assert eng.state.patience >= 1 and eng.patience_limit >= 1
    # fresh engine resumes the already early-stopped checkpoint: must run 0 new steps
    m2 = _tiny_v2("M1")
    opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3)
    eng2 = E.EngineV2(m2, opt2, None, dict(cfg), device="cpu")
    assert eng2.load(tmp_path / "es") is True
    assert eng2.state.patience >= 1
    res2 = eng2.run(5, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[],
                    ckpt_dir=tmp_path / "es")
    assert res2["steps_this_run"] == 0
    assert eng2.state.successful_steps == 2 and eng2.state.attempted_steps == 2
