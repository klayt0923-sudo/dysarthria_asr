"""CPU unit tests for EXP003 v0.1 adapters (no GPU, no audio, no weights).

* V0-V5 trainable parameter counts (V4 <= 4.87M and <= 2% of the base);
* step 0 of every adapter variant is bit-identical to the frozen base
  (``max|delta logit| == 0.0``);
* router receives gradients and the Switch-style balance loss separates
  balanced from collapsed routing;
* V4 computes a finite, non-empty loss in both fp32 and bf16 autocast;
* Module A preserves loudness and its forward takes no label argument.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.models.exp003_adapters import (  # noqa: E402
    ACOUSTIC_STATE_DIM, WHISPER_SMALL, AcousticStateRouter,
    AcousticStateSparseExpertAdapter, PathologicalTFResidualAdapter,
    SparseExpertLoRALinear, acoustic_state_from_mel, inject_variant,
    load_balance_loss, total_params, trainable_params)


def _config():
    from transformers import WhisperConfig
    return WhisperConfig(**WHISPER_SMALL)


def _build():
    from transformers import WhisperForConditionalGeneration
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(_config())
    model.eval()
    return model


EXPECTED_TRAINABLE = {
    "V0": 1_769_472,   # 72 q/v projections x r16
    "V1": 3_244_032,   # 144 proj + 48 FFN, r8
    "V2": 25_752,      # Module A
    "V3": 3_540_356,   # 72 x 4 experts r8 + router
    "V4": 3_566_108,   # Module A + Module B
    "V5": 3_566_108,   # same as V4, dense router
}
BUDGET = 4_870_000


def test_whisper_small_base_size_sane():
    model = _build()
    n = total_params(model)
    assert 240_000_000 <= n <= 245_000_000
    # a freshly built model is trainable; inject_variant freezes it
    inject_variant(model, "V2")
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert frozen > 0.99 * n


@pytest.mark.parametrize("variant", ["V0", "V1", "V2", "V3", "V4", "V5"])
def test_variant_trainable_param_counts(variant):
    model = _build()
    base_total = total_params(model)
    inject_variant(model, variant)
    n = trainable_params(model)
    assert n == EXPECTED_TRAINABLE[variant]
    # every newly added parameter is trainable; base weights stay frozen
    assert total_params(model) - base_total == n
    assert n / base_total <= 0.02
    if variant == "V4":
        assert n <= BUDGET


def test_ref_full_finetune():
    model = _build()
    base_total = total_params(model)
    inject_variant(model, "REF")
    assert trainable_params(model) == base_total


@pytest.mark.parametrize("variant", ["V0", "V1", "V2", "V3", "V4", "V5"])
def test_step0_logits_equal_the_frozen_base(variant):
    model = _build()
    feats = torch.randn(1, 80, 3000) * 0.1
    dec = torch.tensor([[model.config.decoder_start_token_id]])
    with torch.no_grad():
        base = model(input_features=feats, decoder_input_ids=dec).logits
    inject_variant(model, variant)
    model.eval()
    with torch.no_grad():
        new = model(input_features=feats, decoder_input_ids=dec).logits
    delta = float((new - base).abs().max())
    assert delta == 0.0
    assert torch.equal(new, base)


def test_module_a_is_identity_at_init_and_preserves_loudness():
    torch.manual_seed(0)
    adapter = PathologicalTFResidualAdapter()
    mel = torch.rand(2, 80, 300) * 0.5
    out = adapter(mel)
    assert out.shape == mel.shape
    assert torch.equal(out, mel)
    # scaling the input scales the output exactly at init
    out2 = adapter(mel * 0.25)
    assert torch.equal(out2, mel * 0.25)
    # no normalisation sub-module anywhere
    names = [n for n, _ in adapter.named_modules()]
    assert not any("norm" in n.lower() or "rms" in n.lower() for n in names)


def test_module_a_forward_has_no_label_argument():
    params = set(inspect.signature(PathologicalTFResidualAdapter.forward).parameters)
    assert params == {"self", "mel"}


def test_module_b_state_is_audio_only_and_detached():
    torch.manual_seed(0)
    mel = torch.rand(3, 80, 200) * 0.5
    state = acoustic_state_from_mel(mel)
    assert state.shape == (3, ACOUSTIC_STATE_DIM)
    assert not state.requires_grad
    params = set(inspect.signature(AcousticStateSparseExpertAdapter.set_from_mel).parameters)
    assert params == {"self", "mel"}


def test_router_gradients_and_topk_sparsity():
    torch.manual_seed(0)
    router = AcousticStateRouter(17, 4, hidden=16, top_k=2)
    state = torch.randn(8, 17)
    logits, probs, gates, mask = router(state)
    assert gates.shape == (8, 4)
    assert (mask.sum(dim=1) == 2).all()
    assert torch.all(gates[mask == 0] == 0)
    assert torch.allclose(gates.sum(dim=1), torch.ones(8), atol=1e-6)
    loss = load_balance_loss(probs, mask)
    assert torch.isfinite(loss)
    (loss + gates.mean()).backward()
    grads = [p.grad for p in router.parameters()]
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads)


def test_dense_router_activates_every_expert():
    router = AcousticStateRouter(17, 4, hidden=8, top_k=2, dense=True)
    _, probs, gates, mask = router(torch.randn(4, 17))
    assert mask.sum() == 16
    assert torch.allclose(gates, probs, atol=1e-6)


def test_balance_loss_separates_balanced_from_collapsed():
    balanced_probs = torch.full((4, 4), 0.25)
    balanced_mask = torch.eye(4)
    assert float(load_balance_loss(balanced_probs, balanced_mask)) == pytest.approx(1.0, abs=1e-6)
    collapsed_probs = torch.zeros(4, 4)
    collapsed_probs[:, 0] = 1.0
    collapsed_mask = torch.zeros(4, 4)
    collapsed_mask[:, 0] = 1.0
    assert float(load_balance_loss(collapsed_probs, collapsed_mask)) == pytest.approx(4.0, abs=1e-6)


def test_sparse_expert_linear_needs_gates_and_is_identity_at_init():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    layer = SparseExpertLoRALinear(base, n_experts=4, r=2, alpha=4.0)
    x = torch.randn(2, 3, 8)
    x_det = x.detach()
    x_det.requires_grad_(False)
    adapter = AcousticStateSparseExpertAdapter(state_dim=17, n_experts=4, top_k=2)
    adapter.gates = torch.eye(4)[:2]
    layer.adapter = adapter
    out = layer(x_det)
    assert torch.allclose(out, base(x_det), atol=0)
    layer.adapter = None
    with pytest.raises(RuntimeError):
        layer(x_det)


def test_v4_fp32_and_bf16_loss_is_finite():
    model = _build()
    inject_variant(model, "V4")
    feats = torch.randn(1, 80, 3000) * 0.1
    labels = torch.tensor([[model.config.decoder_start_token_id, 100]])
    out32 = model(input_features=feats, labels=labels)
    assert torch.isfinite(out32.loss)
    assert float(out32.loss.item()) > 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out16 = model(input_features=feats, labels=labels)
    assert torch.isfinite(out16.loss)
    assert float(out16.loss.item()) > 0.0


def test_v4_router_balance_loss_is_reachable_and_finite():
    model = _build()
    handles = inject_variant(model, "V4")
    adapter = handles["module_b"]
    feats = torch.randn(2, 80, 3000) * 0.1
    with torch.no_grad():
        model.model.encoder.conv1.tf_adapter(feats)   # Module A
    adapter.set_from_mel(feats)
    loss = adapter.balance_loss()
    assert torch.isfinite(loss)
    loss.backward(retain_graph=True)
    router_grads = [p.grad for p in adapter.router.parameters()]
    assert any(g is not None and float(g.abs().sum()) > 0 for g in router_grads)
