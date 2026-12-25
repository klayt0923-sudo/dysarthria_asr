"""EXP003 P1 (1D-PFGA) CPU tests — new file (old tests untouched)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models import exp003_pfga as PFGA  # noqa: E402
from src.models.exp003_v2_adapters import (CheckpointMismatchError,  # noqa: E402
                                           v2_forward, v2_state_dict)
from src.train import engine_v2 as E  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402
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


def _tiny_p1(seed=0, init_seed=42):
    m = _tiny_model(seed)
    PFGA.inject_pfga(m, seed=init_seed)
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


class _StubTok:
    eot_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"w{int(i)}" for i in ids if int(i) != 2)

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in seqs]


# ---------------------------------------------------------------------------
# 1) exact params + step-0 equivalence
# ---------------------------------------------------------------------------
def test_p1_exact_params_and_step0_equivalence():
    m = _meta_whisper_small()
    PFGA.inject_pfga(m, seed=42)
    n = PFGA.assert_expected_pfga_params(m)
    assert n == 3186852
    assert int(PFGA.EXPECTED_TRAINABLE_P1) == 3186852
    bd = PFGA.pfga_param_breakdown(m)
    assert bd == {"attn_lora": 1769472, "decoder_ffn_lora": 737280,
                  "encoder_ffn_lora": 368640, "pfga": 311460, "other": 0}
    layers = list(m._v2_handle["pfga_layers"].values())
    assert len(layers) == 12
    for l in layers:
        assert sum(p.numel() for p in l.parameters()) == 25955
    # 1 param deviation must fail
    extra = torch.nn.Parameter(torch.zeros(1))
    m.register_parameter("_dummy_extra", extra)
    with pytest.raises(AssertionError):
        PFGA.assert_expected_pfga_params(m)

    # Step-0 exact equivalence with frozen base
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    base = _tiny_model(seed=0).eval()
    with torch.no_grad():
        base_logits = base(input_features=x, decoder_input_ids=ids).logits
    p1 = _tiny_p1(seed=0).eval()
    with torch.no_grad():
        logits = p1(input_features=x, decoder_input_ids=ids).logits
    assert torch.isfinite(logits).all()
    assert float((logits - base_logits).abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 2) gradients after two continuous backward steps
# ---------------------------------------------------------------------------
def test_p1_two_step_all_pfga_params_get_nonzero_grad():
    m = _tiny_p1(seed=0)
    feats, labels, mask = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    # Step-1: up_proj (zero-init) receives its first non-zero grad and is updated;
    # Step-2: gradients reach beta/freq_gate/cue_ln/pw_mix/convs and beta is updated;
    # a final (3rd) backward exposes center_conv's grad now that tanh(beta) != 0
    # (mathematically required by the frozen zero-init chain, no architecture change).
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        with v2_forward(valid_mask=mask):
            loss = m(input_features=feats, labels=labels).loss
        loss.backward()
        if _step < 2:
            opt.step()
    pfga = m._v2_handle["pfga_layers"]["L0"]
    named = dict(pfga.named_parameters())
    required = ["down_proj.weight", "up_proj.weight", "center_conv.weight",
                "periph_convs.0.weight", "periph_convs.1.weight",
                "periph_convs.2.weight", "beta", "cue_ln.weight", "cue_ln.bias",
                "freq_gate.weight", "freq_gate.bias", "pw_mix.weight"]
    for name in required:
        assert name in named, name
        g = named[name].grad
        assert g is not None, f"{name}: grad is None"
        assert float(g.detach().abs().sum()) > 0.0, f"{name}: zero grad after 2 steps"
    # all LoRA params also in graph
    for n_, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, n_


# ---------------------------------------------------------------------------
# 3) padding strict isolation negative test
# ---------------------------------------------------------------------------
def test_p1_padding_isolation_negative():
    m = _tiny_p1(seed=0)
    pfga = m._v2_handle["pfga_layers"]["L0"]
    with torch.no_grad():
        pfga.up_proj.weight.normal_(0.0, 0.05)
        pfga.beta.normal_(0.0, 0.3)
        pfga.freq_gate.weight.normal_(0.0, 0.2)
    B, T, D = 2, 10, m.config.d_model
    g = torch.Generator().manual_seed(7)
    h1 = torch.randn(B, T, D, generator=g)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :7] = True
    mask[1, :4] = True
    h2 = h1.clone()
    h2[~mask] = torch.randn(int((~mask).sum()), D, generator=g) * 10.0
    with v2_forward(valid_mask=mask):
        resid1, alpha1, vl1 = pfga(h1)
    with v2_forward(valid_mask=mask):
        resid2, alpha2, vl2 = pfga(h2)
    assert torch.equal(alpha1[mask], alpha2[mask])
    assert torch.equal(resid1[mask], resid2[mask])
    assert float(resid1[~mask].abs().sum()) == 0.0
    assert float(resid2[~mask].abs().sum()) == 0.0
    assert int(vl1.sum()) == int(vl2.sum()) == int(mask.sum())
    # alpha dtype / shape
    assert alpha1.dtype == torch.float32 and alpha1.shape == (B, T, 3)
    assert abs(float(alpha1.sum(-1).min()) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 4) real bfloat16 autocast: dynamics gate / alpha stay FP32
# ---------------------------------------------------------------------------
def test_p1_autocast_bf16_alpha_stays_fp32():
    m = _tiny_p1(seed=0)
    pfga = m._v2_handle["pfga_layers"]["L0"]
    with torch.no_grad():
        pfga.up_proj.weight.normal_(0.0, 0.05)
        pfga.beta.normal_(0.0, 0.2)
        pfga.freq_gate.weight.normal_(0.0, 0.1)
    B, T, D = 2, 8, m.config.d_model
    h = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 5:] = False
    with v2_forward(valid_mask=mask):
        r_ref, a_ref, _ = pfga(h)
    assert a_ref.dtype == torch.float32
    assert pfga.last_h_rep.dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with v2_forward(valid_mask=mask):
            r_amp, a_amp, _ = pfga(h)
    assert a_amp.dtype == torch.float32
    assert torch.equal(a_amp, a_ref), "bf16 autocast must not perturb FP32 alpha"
    assert torch.equal(r_amp[mask], r_ref[mask])
    assert torch.equal(a_amp[mask], a_ref[mask])


# ---------------------------------------------------------------------------
# 5) A/B/C/D interventions + strict ckpt/best key restore
# ---------------------------------------------------------------------------
def test_p1_interventions_and_strict_restore(tmp_path):
    m = _tiny_p1(seed=0)
    pfga = m._v2_handle["pfga_layers"]["L0"]
    with torch.no_grad():
        pfga.up_proj.weight.normal_(0.0, 0.05)
        pfga.beta.normal_(0.0, 0.3)
        pfga.freq_gate.weight.normal_(0.0, 0.2)
    B, T, D = 2, 12, m.config.d_model
    h = torch.randn(B, T, D)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :9] = True
    mask[1, :5] = True
    outs = {}
    alphas = {}
    for mode in (None, "B", "C", "D"):
        with v2_forward(valid_mask=mask, intervention=mode):
            r, a, _ = pfga(h)
        outs[mode] = r
        alphas[mode] = a
    # B: static uniform alpha
    assert torch.allclose(alphas["B"], torch.full_like(alphas["B"], 1.0 / 3.0), atol=1e-7)
    # C: zero residual
    assert float(outs["C"].abs().sum()) == 0.0
    # A/D residual nonzero
    assert float(outs[None][mask].abs().sum()) > 0
    assert float(outs["D"][mask].abs().sum()) > 0
    # D: per-utterance valid-frame cyclic half-length shift; marginal unchanged
    for b in range(B):
        L = int(mask[b].sum())
        assert torch.equal(alphas["D"][b, :L],
                           torch.roll(alphas[None][b, :L], L // 2, dims=0))
        assert torch.equal(torch.sort(alphas["D"][b, :L].reshape(-1)).values,
                           torch.sort(alphas[None][b, :L].reshape(-1)).values)
        assert float(outs["D"][b, L:].abs().sum()) == 0.0
    assert torch.isfinite(outs["D"]).all()

    # strict ckpt / best restore: delete beta or freq_gate must hard-fail
    feats, labels, msk = _tiny_batch()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    meta = {"variant": "P1", "fold": "fold_05", "seed": 42, "precision": "bf16",
            "config_sha256": "cfg-x", "base_sha256": "base-x"}
    cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
           "seed": 42, "fold": "fold_05", "precision": "bf16",
           "config_sha256": "cfg-x", "base_sha256": "base-x"}
    eng = E.EngineV2(m, opt, None, cfg, device="cpu", meta=meta)

    def bp(step):
        return {"id": step}

    def lf(batch):
        with v2_forward(valid_mask=msk, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss

    eng.run(1, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1],
            ckpt_dir=tmp_path / "c")
    assert (tmp_path / "c" / "ckpt.pt").exists()
    assert (tmp_path / "c" / "best.pt").exists()

    def fresh():
        mm = _tiny_p1(seed=0)
        oo = torch.optim.AdamW([p for p in mm.parameters() if p.requires_grad], lr=1e-3)
        ee = E.EngineV2(mm, oo, None, dict(cfg), device="cpu", meta=dict(meta))
        return mm, ee

    _m0, e0 = fresh()
    assert e0.load(tmp_path / "c") is True

    ck = torch.load(tmp_path / "c" / "ckpt.pt", map_location="cpu", weights_only=False)
    beta_key = next(k for k in ck["model"] if k.endswith(".beta"))
    bad = dict(ck)
    bad["model"] = {k: v for k, v in ck["model"].items() if k != beta_key}
    torch.save(bad, tmp_path / "c" / "ckpt.pt")
    _m1, e1 = fresh()
    with pytest.raises(CheckpointMismatchError):
        e1.load(tmp_path / "c")
    torch.save(ck, tmp_path / "c" / "ckpt.pt")

    best = torch.load(tmp_path / "c" / "best.pt", map_location="cpu", weights_only=False)
    gate_key = next(k for k in best["model"] if ".freq_gate." in k)
    badb = dict(best)
    badb["model"] = {k: v for k, v in best["model"].items() if k != gate_key}
    torch.save(badb, tmp_path / "c" / "best.pt")
    _m2, e2 = fresh()
    assert e2.load(tmp_path / "c") is True
    with pytest.raises(CheckpointMismatchError):
        e2.load_best(tmp_path / "c")


# ---------------------------------------------------------------------------
# 6) P1 production-entry integration: report + interventions + telemetry (no MoE collapse)
# ---------------------------------------------------------------------------
def test_p1_report_interventions_and_telemetry(tmp_path):
    assert "P1" in D1.SUPPORTED_VARIANTS
    assert D1.PFGA_EXPECTED_TRAINABLE == 3186852
    m = _tiny_p1(seed=0)
    pfga = m._v2_handle["pfga_layers"]["L0"]
    with torch.no_grad():
        pfga.up_proj.weight.normal_(0.0, 0.05)
        pfga.beta.normal_(0.0, 0.2)
    g = torch.Generator().manual_seed(13)
    val_items = [
        {"utt_id": "V1", "speaker": "SPK_901", "severity": "mild", "cohort": "dysarthric",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
        {"utt_id": "V2", "speaker": "SPK_905", "severity": "control", "cohort": "control",
         "features": torch.randn(80, 3000, generator=g) * 0.3, "labels": [1, 5, 6, 2],
         "sample_count": 16000, "ref_text": "one two"},
    ]
    udir = tmp_path / "p1unit"
    udir.mkdir()
    report, rpath = D1.finalize_and_write_report(
        m, "P1", val_items, _StubTok(), "cpu", udir,
        {"unit_id": "fold_05|P1", "fold": "fold_05", "variant": "P1",
         "steps": {"total_steps": 4, "successful_steps": 4}})
    assert rpath.exists()
    assert report["collapsed"] is False and report["collapse_flags"] == []
    assert set(report["interventions"].keys()) == {"A", "B", "C", "D"}
    for mode, ev in report["interventions"].items():
        assert "val_ce_loss" in ev and "per_speaker_wer" in ev
    tel = report["pfga_telemetry"]
    assert "L0" in tel
    layer = tel["L0"]
    for k in ("alpha_mean", "alpha_std", "tanh_beta_mean", "pfga_residual_norm",
              "n_valid_frames"):
        assert k in layer, k
    assert len(layer["alpha_mean"]) == 3 and len(layer["alpha_std"]) == 3
    assert len(layer["tanh_beta_mean"]) == 3
    assert layer["pfga_residual_norm"] > 0
    assert "hypotheses" not in json.dumps(report)
    saved = json.loads(rpath.read_text(encoding="utf-8"))
    assert saved["collapsed"] is False


def test_pfga_hardening_mask_shape_prefix_and_holder_missing():
    m = _tiny_p1(seed=0)
    pfga = m._v2_handle["pfga_layers"]["L0"]
    h = torch.randn(2, 8, m.config.d_model)
    # 1) wrong mask shape must raise (no silent full-frame fallback)
    bad_shape = torch.ones(2, 7, dtype=torch.bool)
    with v2_forward(valid_mask=bad_shape):
        with pytest.raises(RuntimeError):
            pfga(h)
    # 2) non-contiguous prefix mask (1 after 0) must raise
    bad_mask = torch.zeros(2, 8, dtype=torch.bool)
    bad_mask[0, 0] = True
    bad_mask[0, 2] = True
    bad_mask[1, :4] = True
    with v2_forward(valid_mask=bad_mask):
        with pytest.raises(RuntimeError):
            pfga(h)
    # 3) valid prefix mask still works
    ok_mask = torch.zeros(2, 8, dtype=torch.bool)
    ok_mask[0, :5] = True
    ok_mask[1, :3] = True
    with v2_forward(valid_mask=ok_mask):
        resid, alpha, _ = pfga(h)
    assert float(resid[~ok_mask].abs().sum()) == 0.0
    # 4) missing holder h must raise (PFGA never silently degrades to plain LoRA)
    fc2 = m.model.encoder.layers[0].fc2
    fc2.holder.clear()
    z = torch.randn(1, 4, m.config.encoder_ffn_dim)
    with pytest.raises(RuntimeError):
        fc2(z)
