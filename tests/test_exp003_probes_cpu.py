"""EXP003 probe variants (F1/F3/X1) + EOS LogitsProcessor CPU tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models import exp003_probes as PR  # noqa: E402
from src.models.exp003_v2_adapters import (CheckpointMismatchError,  # noqa: E402
                                           v2_forward, v2_state_dict)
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


def _tiny_probe(variant, seed=0):
    m = _tiny_model(seed)
    PR.inject_probe(m, variant, seed=42)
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


# ---------------------------------------------------------------------------
# 1) exact params + X1==V1 + step-0 equality
# ---------------------------------------------------------------------------
def test_probe_exact_params_and_step0():
    expected = {"F1": 3282432, "F3": 3467520, "X1": 3244032,
                "X1_F1": 3282432, "X2_F1": 3282432, "X1_F3": 3467520,
                "S4_C8": 3096576, "S8_C12": 3391488, "S12_C4": 3244032}
    for v, want in expected.items():
        m = _meta_whisper_small()
        PR.inject_probe(m, v, seed=42)
        n = PR.assert_expected_probe_params(m, v)
        assert n == want, (v, n, want)
    # V1 parameter count check (legacy inject via probe base)
    m = _meta_whisper_small()
    PR.inject_probe(m, "X1", seed=42)
    assert PR.assert_expected_probe_params(m, "X1") == PR.V1_TRAINABLE == 3244032
    # 1-param deviation hard fail
    extra = nn.Parameter(torch.zeros(1))
    m.register_parameter("_dummy_extra", extra)
    with pytest.raises(AssertionError):
        PR.assert_expected_probe_params(m, "X1")

    # X1 rank redistribution structure on tiny model
    tx = _tiny_probe("X1")
    for layer in tx.model.decoder.layers:
        for nm in ("k_proj", "v_proj"):
            mod = getattr(layer.self_attn, nm)
            assert mod.r == 4 and abs(mod.scaling - 2.0) < 1e-9
            modc = getattr(layer.encoder_attn, nm)
            assert modc.r == 12 and abs(modc.scaling - 2.0) < 1e-9
        for nm in ("q_proj", "out_proj"):
            assert getattr(layer.self_attn, nm).r == 8
            assert getattr(layer.encoder_attn, nm).r == 8
        assert layer.fc1.r == 8 and layer.fc2.r == 8
    for layer in tx.model.encoder.layers:
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            assert getattr(layer.self_attn, nm).r == 8
        assert layer.fc1.r == 8 and layer.fc2.r == 8

    # F1/F3 unfreeze sets on tiny model: encoder LN (and conv1 for F3)
    for v, want_conv in (("F1", False), ("F3", True)):
        m = _tiny_probe(v)
        ln_trainable = all(p.requires_grad for mod in m.model.encoder.modules()
                           if isinstance(mod, nn.LayerNorm) for p in mod.parameters())
        assert ln_trainable
        conv_trainable = all(p.requires_grad for p in m.model.encoder.conv1.parameters())
        assert conv_trainable is want_conv
        assert any("conv1" in n and p.requires_grad for n, p in m.named_parameters()) is want_conv
        assert any("self_attn_layer_norm" in n and p.requires_grad for n, p in m.named_parameters())
        assert any("final_layer_norm" in n and p.requires_grad for n, p in m.named_parameters())
        assert any("encoder.layer_norm" in n and p.requires_grad for n, p in m.named_parameters())
        assert not any("decoder" in n and "layer_norm" in n and p.requires_grad
                       for n, p in m.named_parameters())

    # Step-0 exact equality with frozen base
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 80, 3000, generator=g) * 0.5
    ids = torch.tensor([[1, 5, 6], [1, 7, 8]], dtype=torch.long)
    base = _tiny_model(seed=0).eval()
    with torch.no_grad():
        bl = base(input_features=x, decoder_input_ids=ids).logits
    for v in ("F1", "F3", "X1", "X1_F1", "X2_F1", "X1_F3",
              "S4_C8", "S8_C12", "S12_C4"):
        m = _tiny_probe(v).eval()
        with torch.no_grad():
            lg = m(input_features=x, decoder_input_ids=ids).logits
        assert float((lg - bl).abs().max()) == 0.0, v


def test_combo_variants_structure_and_optimizer_groups():
    # X1_F1 / X1_F3 share X1 rank layout; X2_F1 reassigns all 4 projections/layer
    for v, conv_r in (("X1_F1", 4), ("X1_F3", 4), ("X2_F1", None)):
        m = _tiny_probe(v).eval()
        for layer in m.model.decoder.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                assert getattr(layer.self_attn, nm).r == (4 if v == "X2_F1" else (4 if nm in ("k_proj", "v_proj") else 8))
                assert getattr(layer.encoder_attn, nm).r == (12 if v == "X2_F1" else (12 if nm in ("k_proj", "v_proj") else 8))
                assert abs(getattr(layer.self_attn, nm).scaling - 2.0) < 1e-9
                assert abs(getattr(layer.encoder_attn, nm).scaling - 2.0) < 1e-9
        # encoder attention / FFN stay V1
        for layer in m.model.encoder.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                assert getattr(layer.self_attn, nm).r == 8
            assert layer.fc1.r == 8 and layer.fc2.r == 8
        # LN unfrozen for all combos; conv1 only for X1_F3
        for mod in m.model.encoder.modules():
            if isinstance(mod, nn.LayerNorm):
                assert all(p.requires_grad for p in mod.parameters())
        conv_trainable = all(p.requires_grad for p in m.model.encoder.conv1.parameters())
        assert conv_trainable is (v == "X1_F3")
        assert not any("decoder" in n and "layer_norm" in n and p.requires_grad
                       for n, p in m.named_parameters())
        # optimizer groups
        opt = PR.make_optimizer(m, v, lr=1e-4, weight_decay=0.01,
                                pretrained_lr=1e-5, pretrained_wd=0.0)
        assert len(opt.param_groups) == 2
        pre_ids, lora_ids = set(), set()
        for grp in opt.param_groups:
            if grp["lr"] == pytest.approx(1e-5):
                assert grp["weight_decay"] == 0.0
                pre_ids |= {id(p) for p in grp["params"]}
            else:
                assert grp["lr"] == pytest.approx(1e-4)
                assert grp["weight_decay"] == pytest.approx(0.01)
                lora_ids |= {id(p) for p in grp["params"]}
        assert pre_ids and lora_ids and pre_ids.isdisjoint(lora_ids)
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            assert id(p) in (lora_ids if "lora_" in n else pre_ids), n
        # 2-step backward: every trainable param gets non-zero grad
        feats, labels, mask = _tiny_batch()
        m.train()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with v2_forward(valid_mask=mask):
                loss = m(input_features=feats, labels=labels).loss
            loss.backward()
            if step == 0:
                opt.step()
        zeros = [n for n, p in m.named_parameters()
                 if p.requires_grad and (p.grad is None or float(p.grad.detach().abs().sum()) == 0.0)]
        assert not zeros, f"{v}: zero/missing grads: {zeros[:5]}"


# ---------------------------------------------------------------------------
# 2) F1/F3 optimizer param groups + all parameters get non-zero grads
# ---------------------------------------------------------------------------
def test_f1_f3_optimizer_groups_and_gradients():
    for v in ("F1", "F3"):
        m = _tiny_probe(v)
        opt = PR.make_optimizer(m, v, lr=1e-4, weight_decay=0.01,
                                pretrained_lr=1e-5, pretrained_wd=0.0)
        assert len(opt.param_groups) == 2
        pre_ids = set()
        lora_ids = set()
        for grp in opt.param_groups:
            if grp["lr"] == pytest.approx(1e-5):
                assert grp["weight_decay"] == 0.0
                pre_ids |= {id(p) for p in grp["params"]}
            elif grp["lr"] == pytest.approx(1e-4):
                assert grp["weight_decay"] == pytest.approx(0.01)
                lora_ids |= {id(p) for p in grp["params"]}
            else:
                raise AssertionError("unexpected lr group")
        all_train = {id(p) for p in m.parameters() if p.requires_grad}
        assert pre_ids and lora_ids and pre_ids.isdisjoint(lora_ids)
        assert pre_ids | lora_ids == all_train
        # membership: conv1/LN in pretrained group; lora in LoRA group
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in n:
                assert id(p) in lora_ids, n
            else:
                assert id(p) in pre_ids, n
        if v == "F1":
            assert not any("conv1" in n for n, p in m.named_parameters() if p.requires_grad)
        if v == "F3":
            assert all(id(p) in pre_ids for p in m.model.encoder.conv1.parameters())
        assert any(id(p) in pre_ids for mod in m.model.encoder.modules()
                   if isinstance(mod, nn.LayerNorm) for p in mod.parameters())

        # two-step backward: all trainable params get non-None, non-zero grads
        feats, labels, mask = _tiny_batch()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with v2_forward(valid_mask=mask):
                loss = m(input_features=feats, labels=labels).loss
            loss.backward()
            if step == 0:
                opt.step()
        zeros = []
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None, n
            if float(p.grad.detach().abs().sum()) == 0.0:
                zeros.append(n)
        assert not zeros, f"{v}: zero grad after 2 steps: {zeros[:5]}"
    # X1 optimizer: single LoRA group lr=1e-4, wd=0.01
    mx = _tiny_probe("X1")
    ox = PR.make_optimizer(mx, "X1", lr=1e-4, weight_decay=0.01)
    assert len(ox.param_groups) == 1
    assert ox.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert ox.param_groups[0]["weight_decay"] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 3) F3 strict checkpoint save/restore (tampered conv1 / LN keys fail)
# ---------------------------------------------------------------------------
def _fresh_engine(model, meta):
    cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
           "seed": 42, "fold": "fold_05", "precision": "bf16",
           "config_sha256": "cfg-x", "base_sha256": "base-x"}
    eng = E.EngineV2(model, None, None, cfg, device="cpu", meta=dict(meta))
    return eng


def test_f3_strict_restore_full_trainable_including_conv1_ln(tmp_path):
    m = _tiny_probe("F3")
    opt = PR.make_optimizer(m, "F3", lr=1e-4, weight_decay=0.01,
                            pretrained_lr=1e-5, pretrained_wd=0.0)
    meta = {"variant": "F3", "fold": "fold_05", "seed": 42, "precision": "bf16",
            "config_sha256": "cfg-x", "base_sha256": "base-x",
            "code_sha256": "code-x", "data_slice_sha256": "slice-x",
            "shuffle_policy": "deterministic_per_seed_epoch_v1"}
    cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
           "seed": 42, "fold": "fold_05", "precision": "bf16",
           "config_sha256": "cfg-x", "base_sha256": "base-x",
           "code_sha256": "code-x", "data_slice_sha256": "slice-x",
           "shuffle_policy": "deterministic_per_seed_epoch_v1"}
    eng = E.EngineV2(m, opt, None, dict(cfg), device="cpu", meta=dict(meta))
    feats, labels, mask = _tiny_batch()

    def bp(step):
        return {"id": step}

    def lf(batch):
        with v2_forward(valid_mask=mask, routes=eng.routes):
            return m(input_features=feats, labels=labels).loss

    eng.run(1, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1],
            ckpt_dir=tmp_path / "f3")
    ck = torch.load(tmp_path / "f3" / "ckpt.pt", map_location="cpu", weights_only=False)
    keys = list(ck["model"].keys())
    assert any("conv1.weight" in k for k in keys)
    assert any("conv1.bias" in k for k in keys)
    assert any("self_attn_layer_norm.weight" in k for k in keys)
    assert any("final_layer_norm.bias" in k for k in keys)
    assert any("encoder.layer_norm.weight" in k for k in keys)

    def fresh():
        mm = _tiny_probe("F3")
        oo = PR.make_optimizer(mm, "F3", lr=1e-4, weight_decay=0.01,
                               pretrained_lr=1e-5, pretrained_wd=0.0)
        ee = E.EngineV2(mm, oo, None, dict(cfg), device="cpu", meta=dict(meta))
        return mm, ee

    _m0, e0 = fresh()
    assert e0.load(tmp_path / "f3") is True
    # delete conv1 weight key -> hard failure
    conv_key = next(k for k in ck["model"] if "conv1.weight" in k)
    bad = dict(ck)
    bad["model"] = {k: v for k, v in ck["model"].items() if k != conv_key}
    torch.save(bad, tmp_path / "f3" / "ckpt.pt")
    _m1, e1 = fresh()
    with pytest.raises(CheckpointMismatchError):
        e1.load(tmp_path / "f3")
    torch.save(ck, tmp_path / "f3" / "ckpt.pt")
    # delete encoder LN key from best.pt -> load_best hard failure
    best = torch.load(tmp_path / "f3" / "best.pt", map_location="cpu", weights_only=False)
    ln_key = next(k for k in best["model"] if "final_layer_norm.weight" in k)
    badb = dict(best)
    badb["model"] = {k: v for k, v in best["model"].items() if k != ln_key}
    torch.save(badb, tmp_path / "f3" / "best.pt")
    _m2, e2 = fresh()
    assert e2.load(tmp_path / "f3") is True
    with pytest.raises(CheckpointMismatchError):
        e2.load_best(tmp_path / "f3")


# ---------------------------------------------------------------------------
# 4) EOS LogitsProcessor only perturbs the eos column
# ---------------------------------------------------------------------------
def test_eos_bias_logits_processor_only_touches_eos_column():
    eos = 7
    for shape in ((3, 20), (2, 4, 20)):
        scores = torch.randn(*shape)
        orig = scores.clone()
        proc = PR.EOSBiasLogitsProcessor(eos, 1.5)
        out = proc(None, scores)
        assert out.shape == scores.shape
        assert torch.equal(scores, orig), "processor must not mutate input scores"
        # all non-eos columns bitwise unchanged
        mask = torch.ones(shape[-1], dtype=torch.bool)
        mask[eos] = False
        assert torch.equal(out[..., mask], scores[..., mask])
        # eos column shifted exactly by delta
        assert torch.equal(out[..., eos], scores[..., eos] + 1.5)
    # delta=0 leaves values unchanged
    scores = torch.randn(4, 10)
    proc0 = PR.EOSBiasLogitsProcessor(3, 0.0)
    assert torch.equal(proc0(None, scores), scores)
    # composition in LogitsProcessorList works
    from transformers import LogitsProcessorList
    lst = LogitsProcessorList([PR.EOSBiasLogitsProcessor(eos, 2.0)])
    scores = torch.randn(2, 20)
    out = lst(torch.zeros(2, 1, dtype=torch.long), scores)
    assert torch.equal(out[:, :eos], scores[:, :eos])
    assert torch.equal(out[:, eos], scores[:, eos] + 2.0)
    assert torch.equal(out[:, eos + 1:], scores[:, eos + 1:])

    # integration sanity: probes registered in D1 dispatch + code digest
    assert "src/models/exp003_probes.py" in D1.CODE_FILES
    for v in PR.PROBE_VARIANTS:
        assert v in D1.SUPPORTED_VARIANTS
        assert D1.PROBE_EXPECTED_TRAINABLE[v] == PR.EXPECTED_TRAINABLE_PROBE[v]


def test_stagec_probes_structure_init_groups_and_strict_restore(tmp_path):
    from src.models.exp003_adapters import inject_variant as legacy_inject
    # rank layouts + frozen encoder/LN + optimizer single group
    expect = {
        "S4_C8": {"self_kv": 4, "cross_kv": 8},
        "S8_C12": {"self_kv": 8, "cross_kv": 12},
        "S12_C4": {"self_kv": 12, "cross_kv": 4},
    }
    for v, rk in expect.items():
        m = _tiny_probe(v)
        for layer in m.model.decoder.layers:
            assert layer.self_attn.k_proj.r == rk["self_kv"]
            assert layer.self_attn.v_proj.r == rk["self_kv"]
            assert layer.encoder_attn.k_proj.r == rk["cross_kv"]
            assert layer.encoder_attn.v_proj.r == rk["cross_kv"]
            # untouched projections remain V1 r=8
            assert layer.self_attn.q_proj.r == 8 and layer.self_attn.out_proj.r == 8
            assert layer.encoder_attn.q_proj.r == 8 and layer.encoder_attn.out_proj.r == 8
            assert layer.fc1.r == 8 and layer.fc2.r == 8
            # scaling alpha/r = 2 for all modified projections
            for attn, names in ((layer.self_attn, ("k_proj", "v_proj")),
                                (layer.encoder_attn, ("k_proj", "v_proj"))):
                for nm in names:
                    assert abs(getattr(attn, nm).scaling - 2.0) < 1e-9
        for layer in m.model.encoder.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                assert getattr(layer.self_attn, nm).r == 8
            assert layer.fc1.r == 8 and layer.fc2.r == 8
        # no pretrained params unfrozen
        assert all("lora_" in n for n, p in m.named_parameters() if p.requires_grad)
        assert not any("conv1" in n and p.requires_grad for n, p in m.named_parameters())
        assert not any("layer_norm" in n and p.requires_grad for n, p in m.named_parameters())
        opt = PR.make_optimizer(m, v, lr=1e-4, weight_decay=0.01)
        assert len(opt.param_groups) == 1
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
        assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
        # one backward: all trainable params grad not None
        feats, labels, mask = _tiny_batch()
        opt.zero_grad(set_to_none=True)
        with v2_forward(valid_mask=mask):
            loss = m(input_features=feats, labels=labels).loss
        loss.backward()
        for n, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"{v}: {n} grad is None"
        # strict checkpoint restore: deleting a key from ckpt or best must fail
        meta = {"variant": v, "fold": "fold_05", "seed": 42, "precision": "bf16",
                "config_sha256": "cfg-x", "base_sha256": "base-x"}
        cfg = {"steps_per_epoch": 2, "early_stopping_patience": 9, "max_grad_norm": 1.0,
               "seed": 42, "fold": "fold_05", "precision": "bf16",
               "config_sha256": "cfg-x", "base_sha256": "base-x"}
        m_eng = _tiny_probe(v)
        o_eng = PR.make_optimizer(m_eng, v, lr=1e-4, weight_decay=0.01)
        eng = E.EngineV2(m_eng, o_eng, None, dict(cfg), device="cpu", meta=dict(meta))

        def bp(step):
            return {"id": step}

        def lf(batch):
            with v2_forward(valid_mask=mask, routes=eng.routes):
                return m_eng(input_features=feats, labels=labels).loss

        eng.run(1, bp, lf, lambda: {"val_ce_loss": 1.0}, eval_steps=[1],
                ckpt_dir=tmp_path / v)
        ck = torch.load(tmp_path / v / "ckpt.pt", map_location="cpu", weights_only=False)
        best = torch.load(tmp_path / v / "best.pt", map_location="cpu", weights_only=False)
        kdel = next(iter(ck["model"]))
        bad = dict(ck); bad["model"] = {k: x for k, x in ck["model"].items() if k != kdel}
        torch.save(bad, tmp_path / v / "ckpt.pt")
        mm = _tiny_probe(v)
        ee = E.EngineV2(mm, PR.make_optimizer(mm, v), None, dict(cfg), device="cpu",
                        meta=dict(meta))
        with pytest.raises(CheckpointMismatchError):
            ee.load(tmp_path / v)
        torch.save(ck, tmp_path / v / "ckpt.pt")
        kdel2 = next(iter(best["model"]))
        badb = dict(best); badb["model"] = {k: x for k, x in best["model"].items() if k != kdel2}
        torch.save(badb, tmp_path / v / "best.pt")
        mm2 = _tiny_probe(v)
        ee2 = E.EngineV2(mm2, PR.make_optimizer(mm2, v), None, dict(cfg), device="cpu",
                         meta=dict(meta))
        assert ee2.load(tmp_path / v) is True
        with pytest.raises(CheckpointMismatchError):
            ee2.load_best(tmp_path / v)

    # Unchanged projections keep bitwise V1 init; changed ones use same init scheme
    torch.manual_seed(0)
    base1 = _tiny_model(0)
    legacy_inject(base1, "V1")
    torch.manual_seed(0)
    base2 = _tiny_model(0)
    PR.inject_probe(base2, "S4_C8")
    sd1 = base1.state_dict(); sd2 = base2.state_dict()
    # self q_proj/out_proj & cross all projections & encoder attn unchanged
    for layer_i, (l1, l2) in enumerate(zip(base1.model.decoder.layers,
                                           base2.model.decoder.layers)):
        for nm in ("q_proj", "out_proj"):
            for suf in ("lora_A", "lora_B"):
                assert torch.equal(getattr(getattr(l1.self_attn, nm), suf),
                                   getattr(getattr(l2.self_attn, nm), suf))
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            for suf in ("lora_A", "lora_B"):
                assert torch.equal(getattr(getattr(l1.encoder_attn, nm), suf),
                                   getattr(getattr(l2.encoder_attn, nm), suf))
        assert l2.self_attn.k_proj.r == 4 and l2.self_attn.v_proj.r == 4


def test_diagnosis_script_contract():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "diag_checkpoints", REPO / "scripts" / "diagnose_exp003_v2_checkpoints.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert tuple(mod.EOS_DELTAS) == (0.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert [b[0] for b in mod.DURATION_BUCKETS] == ["1-2s", "2-3.5s", ">=3.5s"]
    assert [k for k, _ in mod.PROMPT_CLASS] == [
        "digit", "command_word", "letter", "common_word", "uncommon_word"]
    assert mod._real_id_re().search("SPK_001") is None
    assert mod._real_id_re().search("sample text") is None
    assert mod.align_counts(["a", "b"], ["a", "c", "d"]) == (1, 0, 1)


def test_diagnosis_rich_cohort_stats_and_sweep_schema():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "diag_rich", REPO / "scripts" / "diagnose_exp003_v2_checkpoints.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [
        {"spk": "SPK_001", "severity": "mild", "cohort": "dysarthric",
         "prompt_kind": "digit", "dur_s": 1.5, "ref_words": 2, "hyp_words": 3,
         "ref_chars": 5, "char_edits": 1, "S": 1, "D": 0, "I": 1,
         "word_edits": 2, "exact": False, "ins_any": True, "multi_ins": False,
         "empty": False, "len1": False, "len2": False, "len_ge3": True,
         "len_ge5": False, "repeat3": False},
        {"spk": "SPK_002", "severity": "control", "cohort": "control",
         "prompt_kind": "common_word", "dur_s": 2.5, "ref_words": 1,
         "hyp_words": 1, "ref_chars": 3, "char_edits": 0, "S": 0, "D": 0,
         "I": 0, "word_edits": 0, "exact": True, "ins_any": False,
         "multi_ins": False, "empty": False, "len1": True, "len2": False,
         "len_ge3": False, "len_ge5": False, "repeat3": False},
    ]
    a = mod.agg_full(rows)
    assert a["patient_macro_wer"] == 1.0 and a["control_macro_wer"] == 0.0
    assert set(a["cohorts"].keys()) == {"dysarthric", "control"}
    assert len(a["per_speaker"]) == 2 and "profound" in a["per_severity"]
    assert a["length_dist"]["len_ge3"] == 0.5
    ent = mod._sweep_entry(3.0, rows)
    for k in ("delta", "patient_macro_wer", "control_macro_wer", "patient_macro_cer",
              "control_macro_cer", "wer_pooled", "cer_pooled", "S", "D", "I",
              "exact_acc", "empty_rate", "ins_any_rate", "multi_ins_rate",
              "repeat_loop_rate", "length_dist", "cohorts"):
        assert k in ent, k
    assert ent["D_pp"] == 0.0 and ent["S_pp"] == 33.3333
    assert mod.char_edits("abc", "axc") == 1
    assert mod.has_repeat3(["a", "a", "a"]) and not mod.has_repeat3(["a", "a"])
