"""EXP003 v0.1 adapters — Module A (time-frequency residual) + Module B (sparse LoRA experts).

Pure 1-D / time-frequency operations. The Whisper-small.en base stays frozen
(241.7M params as instantiated by transformers; ~243.5M as named in the spec) and
every adapter is zero-initialised, so **step 0 is bit-identical to the base model**.

Design
------
Module A — ``PathologicalTFResidualAdapter``
    Front-end module on the log-mel tensor (B, 80, T). It multiplies each
    (frequency band, time band) strip by ``1 + g`` (g starts at 0) and adds a
    zero-initialised conv residual. It does **not** add an utterance-level RMS
    normalisation; it does allow learned time-frequency amplitude modulation.

Module B — ``AcousticStateSparseExpertAdapter``
    Computes an acoustic-state vector directly from Whisper's normalised log-mel
    tensor (band statistics and a high/low mean difference — no extra log, no
    clamp; **never a severity label**). A small MLP produces expert logits and
    **Top-2 sparse activation / sparse gating (4 experts, choose 2)** gates
    low-rank updates on every attention ``q_proj`` / ``v_proj`` of the frozen
    base. This is activation gating only: every expert matmul is evaluated and
    masked, so it does **not** claim computational sparsity or a FLOPs reduction.
    ``load_balance_loss`` is the Switch-style auxiliary term that keeps experts
    from collapsing.

Variants (``experiments/exp_003_innovation/exp003_config.yaml``)
    V0  EXP001 B2 parity: LoRA r16 / alpha 32 / dropout 0.05 on q_proj, v_proj
    V1  wide LoRA capacity control: r8 on every projection + FFN (fc1/fc2)
    V2  Module A only
    V3  Module B only
    V4  Module A + Module B
    V5  Module A + Module B with a **dense** router (every expert active)
    V6  V0 B2 LoRA + Module A
    REF EXP001 B3: full fine-tuning reference (not budget-capped)
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import nn

# Whisper-small.en dimensions (config verified against the frozen checkpoint).
WHISPER_SMALL = {
    "vocab_size": 51864, "d_model": 768, "encoder_layers": 12, "decoder_layers": 12,
    "encoder_attention_heads": 12, "decoder_attention_heads": 12,
    "encoder_ffn_dim": 3072, "decoder_ffn_dim": 3072, "num_mel_bins": 80,
    "max_source_positions": 1500, "max_target_positions": 448,
}

VARIANT_TARGETS = {"V0": ("q_proj", "v_proj")}
V1_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
MODULE_B_TARGETS = ("q_proj", "v_proj")


# ---------------------------------------------------------------------------
# LoRA (parity with EXP001 B2 / V1 wide capacity control)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Frozen base linear + low-rank update; B is zero so step 0 equals the base."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0,
                 dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(self.dropout(x), self.lora_A)
        delta = F.linear(delta, self.lora_B) * self.scaling
        return out + delta


# ---------------------------------------------------------------------------
# Module A — pathological time-frequency residual adapter
# ---------------------------------------------------------------------------
class PathologicalTFResidualAdapter(nn.Module):
    """Log-mel (B, 80, T) -> (B, 80, T); zero-init residual.

    No utterance-level RMS normalisation is introduced; the learned per-band
    gains and the residual branch may modulate time-frequency amplitudes.
    """

    def __init__(self, n_mels: int = 80, hidden: int = 32, n_freq_bands: int = 8,
                 n_time_bands: int = 4, kernel: int = 5):
        super().__init__()
        if n_mels % n_freq_bands:
            raise ValueError("n_mels must be divisible by n_freq_bands")
        self.n_mels = n_mels
        self.n_freq_bands = n_freq_bands
        self.n_time_bands = n_time_bands
        self.freq_gain = nn.Parameter(torch.zeros(n_freq_bands))
        self.tf_gain = nn.Parameter(torch.zeros(n_freq_bands, n_time_bands))
        self.conv1 = nn.Conv1d(n_mels, hidden, kernel, padding=kernel // 2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden, n_mels, kernel, padding=kernel // 2)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def band_gain(self, n_frames: int):
        rep = self.n_mels // self.n_freq_bands
        fg = self.freq_gain.repeat_interleave(rep)                    # (80,)
        tg = self.tf_gain.repeat_interleave(rep, dim=0)               # (80, n_time_bands)
        t_idx = (torch.arange(n_frames, device=self.freq_gain.device)
                 * self.n_time_bands // max(1, n_frames))
        return 1.0 + fg[:, None] + tg[:, t_idx]

    def forward(self, mel: torch.Tensor):
        if mel.dim() != 3:
            raise ValueError(f"mel must be (B, 80, T), got {tuple(mel.shape)}")
        gain = self.band_gain(mel.shape[-1])
        out = mel * gain.unsqueeze(0)
        residual = self.conv2(self.act(self.conv1(out)))
        return out + residual


# ---------------------------------------------------------------------------
# Module B — acoustic-state sparse LoRA experts
# ---------------------------------------------------------------------------
def acoustic_state_from_mel(mel: torch.Tensor, n_bands: int = 8) -> torch.Tensor:
    """Per-utterance acoustic state (B, 17) from Whisper's normalised log-Mel.

    ``mel`` is already a log-magnitude input (the WhisperFeatureExtractor output,
    roughly in [-1, 1] and negative for quiet bands), so no further ``log`` or
    ``clamp`` is applied: band means, band stds and the high-low mean difference
    are computed directly on it. Detached: the router is trained, the front end
    is not differentiated through. No label, no cross-example statistics.
    """
    if mel.dim() != 3:
        raise ValueError(f"mel must be (B, 80, T), got {tuple(mel.shape)}")
    b, f, t = mel.shape
    width = f // n_bands
    band = mel[:, :width * n_bands].reshape(b, n_bands, width, t)
    band_mean = band.mean(dim=(2, 3))
    band_std = band.std(dim=(2, 3))
    half = f // 2
    hi = mel[:, half:].mean(dim=(1, 2))
    lo = mel[:, :half].mean(dim=(1, 2))
    return torch.cat([band_mean, band_std, (hi - lo).unsqueeze(1)], dim=1).detach()


ACOUSTIC_STATE_DIM = 17  # 2 * 8 bands + 1 spectral ratio


class AcousticStateRouter(nn.Module):
    """State -> expert logits; Top-2 sparse activation (or dense) gating."""

    def __init__(self, state_dim: int, n_experts: int, hidden: int = 64,
                 top_k: int = 2, dense: bool = False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_experts))
        self.n_experts = int(n_experts)
        self.dense = bool(dense)
        self.top_k = self.n_experts if dense else int(top_k)

    def forward(self, state: torch.Tensor):
        logits = self.net(state)
        probs = F.softmax(logits, dim=-1)
        if self.top_k >= self.n_experts:
            mask = torch.ones_like(probs)
        else:
            top = probs.topk(self.top_k, dim=-1).indices
            mask = torch.zeros_like(probs).scatter_(1, top, 1.0)
        gates = probs * mask
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return logits, probs, gates, mask


def load_balance_loss(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Switch-style auxiliary loss: E * sum_e f_e * P_e (top-2 aware).

    ``f_e`` = routing fraction of expert e, normalised so that sum_e f_e = 1
    (for Top-2 / 4 experts, f_e = fraction of tokens whose top-2 set contains e,
    divided by the 2 selected slots), ``P_e`` = mean gate probability of e.

    With Top-2 over E=4: perfectly balanced routing gives 1.0; routing everything
    to the same two experts gives 2.0, which is the top-2 upper bound (Top-2 can
    never put a token on a single expert, so the top-1 collapse value E is
    unreachable). The loss is used only on V3/V4 (lambda_bal = 0.01).
    """
    n_experts = probs.shape[-1]
    f = mask.mean(dim=0)
    f = f / f.sum().clamp_min(1e-12)
    p = probs.mean(dim=0)
    return n_experts * (f * p).sum()


class SparseExpertLoRALinear(nn.Module):
    """Frozen base linear + E LoRA experts, gated per example by the adapter state."""

    def __init__(self, base: nn.Linear, n_experts: int = 4, r: int = 8,
                 alpha: float = 16.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"SparseExpertLoRALinear expects nn.Linear, got {type(base)!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.n_experts = int(n_experts)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.A = nn.Parameter(torch.empty(self.n_experts, self.r, base.in_features))
        self.B = nn.Parameter(torch.zeros(self.n_experts, base.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.adapter = None

    def forward(self, x):
        if self.adapter is None:
            raise RuntimeError("SparseExpertLoRALinear is not bound to an adapter")
        gates = self.adapter.gates
        if gates is None or gates.shape[0] != x.shape[0]:
            raise RuntimeError(
                f"expert gates missing or batch mismatch: gates={None if gates is None else tuple(gates.shape)} "
                f"x={tuple(x.shape)}")
        out = self.base(x)
        for e in range(self.n_experts):
            delta = F.linear(F.linear(x, self.A[e]), self.B[e])
            out = out + (gates[:, e].view(-1, 1, 1) * self.scaling) * delta
        return out


class AcousticStateSparseExpertAdapter(nn.Module):
    """Owns the router, the acoustic state, and the per-layer expert gates."""

    def __init__(self, state_dim: int = ACOUSTIC_STATE_DIM, n_experts: int = 4,
                 top_k: int = 2, dense: bool = False, hidden: int = 64,
                 n_bands: int = 8):
        super().__init__()
        self.n_bands = n_bands
        self.router = AcousticStateRouter(state_dim, n_experts, hidden=hidden,
                                          top_k=top_k, dense=dense)
        self.n_experts = int(n_experts)
        self.top_k = self.router.top_k
        self.gates = None
        self._probs = None
        self._mask = None
        self.layers: List[SparseExpertLoRALinear] = []

    def bind(self, layer: SparseExpertLoRALinear):
        layer.adapter = self
        self.layers.append(layer)

    def set_from_mel(self, mel: torch.Tensor):
        state = acoustic_state_from_mel(mel, n_bands=self.n_bands)
        _logits, probs, gates, mask = self.router(state)
        self.gates, self._probs, self._mask = gates, probs, mask
        return gates

    def balance_loss(self):
        if self._probs is None or self._mask is None:
            raise RuntimeError("router has not run yet")
        return load_balance_loss(self._probs, self._mask)


class _MelTap(nn.Module):
    """Front-end hook: Module A then state extraction, then the original conv1."""

    def __init__(self, conv: nn.Conv1d, tf_adapter: nn.Module = None,
                 sparse_adapter: AcousticStateSparseExpertAdapter = None):
        super().__init__()
        self.conv = conv
        self.tf_adapter = tf_adapter
        self.sparse_adapter = sparse_adapter
        # Whisper's encoder reads conv1.stride / kernel_size for its shape checks;
        # mirror the conv geometry so the wrapper is drop-in.
        for attr in ("stride", "kernel_size", "padding", "dilation", "groups",
                     "in_channels", "out_channels"):
            setattr(self, attr, getattr(conv, attr))

    def forward(self, x):
        if self.tf_adapter is not None:
            x = self.tf_adapter(x)
        if self.sparse_adapter is not None:
            self.sparse_adapter.set_from_mel(x)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Variant injection
# ---------------------------------------------------------------------------
def _named_linears(model: nn.Module, targets):
    out = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            out.append((name, module))
    return out


def _replace(model: nn.Module, dotted: str, new: nn.Module):
    parent_name, attr = dotted.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    setattr(parent, attr, new)


def inject_variant(model, variant: str, *, lora_r=None, n_experts: int = 4,
                   top_k: int = 2, expert_r: int = 8, expert_alpha: float = 16.0,
                   dense: bool = False):
    """Attach the adapters of ``variant`` to ``model`` in place; returns handles."""
    variant = str(variant).upper()
    if variant in ("REF", "B3"):
        for p in model.parameters():
            p.requires_grad_(True)
        return {"variant": variant, "handles": {}}

    for p in model.parameters():
        p.requires_grad_(False)
    handles: Dict[str, object] = {}

    if variant == "V0" or variant == "V6":
        r = 16 if lora_r is None else int(lora_r)
        for name, mod in _named_linears(model, VARIANT_TARGETS["V0"]):
            _replace(model, name, LoRALinear(mod, r=r, alpha=32.0, dropout=0.05))
        handles["kind"] = "lora"
    if variant == "V1":
        r = 8 if lora_r is None else int(lora_r)
        for name, mod in _named_linears(model, V1_TARGETS):
            _replace(model, name, LoRALinear(mod, r=r, alpha=16.0, dropout=0.0))
        handles["kind"] = "wide_lora"
    if variant in ("V2", "V3", "V4", "V5", "V6"):
        tf_adapter = None
        sparse = None
        if variant in ("V2", "V4", "V5", "V6"):
            tf_adapter = PathologicalTFResidualAdapter()
            handles["module_a"] = tf_adapter
        if variant in ("V3", "V4", "V5"):
            sparse = AcousticStateSparseExpertAdapter(
                n_experts=n_experts, top_k=top_k,
                dense=(variant == "V5" or dense))
            for name, mod in _named_linears(model, MODULE_B_TARGETS):
                layer = SparseExpertLoRALinear(mod, n_experts=n_experts,
                                               r=expert_r, alpha=expert_alpha)
                _replace(model, name, layer)
                sparse.bind(layer)
            handles["module_b"] = sparse
        conv1 = model.model.encoder.conv1
        model.model.encoder.conv1 = _MelTap(conv1, tf_adapter=tf_adapter,
                                            sparse_adapter=sparse)
        handles["kind"] = variant
    if variant not in ("V0", "V1", "V2", "V3", "V4", "V5", "V6"):
        raise ValueError(f"unknown variant {variant!r}")
    handles["variant"] = variant
    return handles


def trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def variant_report(model, variant: str) -> dict:
    total = total_params(model)
    trainable = trainable_params(model)
    return {"variant": variant, "total_params": total, "trainable_params": trainable,
            "trainable_fraction": (trainable / total) if total else 0.0}


VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "REF")
