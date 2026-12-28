"""EXP003 wallbreaker probes W1/W2/W3 (new independent file; frozen variants untouched).

W1 = V1 LoRA (192 linears, r=8 alpha=16) + proj_out low-rank bypass (r=16 alpha=32,
     tied embed/proj_out weight kept frozen) + all Enc/Dec LayerNorm unfrozen +
     Encoder Conv2 low-rank bypass (r=32 alpha=64); 4,279,680 trainable.
W2 = same pathways as W1, but the 192 linears are PiSSA+DoRA (FP32 SVD top-8;
     W_res = W - (alpha/r) B A; learnable row magnitude m); 4,482,432 trainable.
W3 = W1 + AuroRA nonlinear bottleneck (M SiLU, zero-init) on 192 LoRAs +
     Diff-CrossAttn residual on 12 decoder cross-attentions (Q_noise/K_noise
     768->4->768 + per-head lambda zero-init); 4,441,104 trainable.
W2_core = PiSSA+DoRA on the 192 linears only; 3,446,784 trainable.
W2 ablation variants (Table 3, each removes exactly one W2 component):
  W2_no_dora = PiSSA + boundary pathways, no DoRA magnitude; 4,279,680
  W2_no_pissa = DoRA + boundary pathways, standard LoRA initialization; 4,482,432
  W2_no_proj = PiSSA+DoRA + Conv2 + All-LN, no proj_out bypass; 3,640,320
  W2_no_conv_ln = PiSSA+DoRA + proj_out, no Conv2/All-LN; 4,288,896

All variants: initial step equals the frozen base within <1e-4; frozen tied
embed_tokens.weight / proj_out.weight stay requires_grad=False; trainable-key
state restore is deterministic (PiSSA rebuilds the same W_res before loading
A/B[/m], never double-applying the residual base).
"""
from __future__ import annotations

import hashlib
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.exp003_adapters import (
    V1_TARGETS,
    inject_variant as _legacy_inject_variant,
)

WALLBREAKER_VARIANTS = ("W1", "W2", "W3", "W2_core",
                        "W2_no_dora", "W2_no_pissa", "W2_no_proj",
                        "W2_no_conv_ln")
_CANON = {v.upper(): v for v in WALLBREAKER_VARIANTS}
EXPECTED_TRAINABLE_WB = {
    "W1": 4279680, "W2": 4482432, "W3": 4441104, "W2_core": 3446784,
    "W2_no_dora": 4279680, "W2_no_pissa": 4482432,
    "W2_no_proj": 3640320, "W2_no_conv_ln": 4288896,
}
WB_LR_ADAPTER = 1e-4
WB_WD_ADAPTER = 0.01
WB_LR_LN = 1e-5
WB_WD_LN = 0.0


def canonical_variant(variant) -> Optional[str]:
    return _CANON.get(str(variant).upper())


def _is_small(model) -> bool:
    cfg = getattr(model, "config", None)
    return (cfg is not None and getattr(cfg, "d_model", None) == 768
            and getattr(cfg, "encoder_layers", None) == 12
            and getattr(cfg, "decoder_layers", None) == 12
            and getattr(cfg, "encoder_ffn_dim", None) == 3072
            and getattr(cfg, "decoder_ffn_dim", None) == 3072)


def _freeze_all(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _replace_module(model, dotted: str, new: nn.Module) -> None:
    parent_name, attr = dotted.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    setattr(parent, attr, new)


def _target_names(model):
    return [name for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear)
            and name.rsplit(".", 1)[-1] in V1_TARGETS]


class ProjOutBypass(nn.Module):
    """Frozen tied output head + low-rank residual bypass (B=0 init)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        if dev.type == "meta":
            self.A = nn.Parameter(torch.empty(self.r, base.in_features, device=dev, dtype=dt))
            self.B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=dt))
        else:
            self.A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=dt))
            self.B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=dt))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scaling


class Conv2Bypass(nn.Module):
    """Frozen original Conv2 + low-rank parallel conv bypass (up zero-init)."""

    def __init__(self, base: nn.Conv1d, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        if dev.type == "meta":
            self.down = nn.Conv1d(base.in_channels, self.r, 3, stride=2, padding=1,
                                  bias=False, device=dev, dtype=dt)
            self.up = nn.Conv1d(self.r, base.out_channels, 1, bias=False, device=dev, dtype=dt)
        else:
            self.down = nn.Conv1d(base.in_channels, self.r, 3, stride=2, padding=1,
                                  bias=False, dtype=dt)
            self.up = nn.Conv1d(self.r, base.out_channels, 1, bias=False, dtype=dt)
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get("_modules", {}).get("base")
            if base is not None:
                return getattr(base, name)
            raise

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scaling


class PiSSADoRALinear(nn.Module):
    """PiSSA initialised LoRA + DoRA magnitude-direction decoupling."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        out_f, in_f = base.out_features, base.in_features
        self.base_layer = nn.Linear(in_f, out_f, bias=base.bias is not None,
                                    device=dev, dtype=dt)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        if dev.type == "meta":
            self.A = nn.Parameter(torch.empty(self.r, in_f, device=dev, dtype=dt))
            self.B = nn.Parameter(torch.empty(out_f, self.r, device=dev, dtype=dt))
            self.m = nn.Parameter(torch.empty(out_f, device=dev, dtype=dt))
            return
        W = base.weight.detach().float().cpu()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        A = Vh[:self.r, :].clone()
        B = U[:, :self.r] * (S[:self.r] / self.scaling).unsqueeze(0)
        W_res = W - self.scaling * (B @ A)
        # Reject silent mismatch if a different LAPACK build/thread plan reconstructs W_res.
        digest = hashlib.sha256(W_res.contiguous().numpy().tobytes()).digest()
        self.register_buffer("pissa_res_sha256", torch.tensor(list(digest), dtype=torch.uint8, device=dev))
        row_norm = torch.linalg.vector_norm(W, dim=1)
        self.A = nn.Parameter(A.to(device=dev, dtype=dt))
        self.B = nn.Parameter(B.to(device=dev, dtype=dt))
        self.m = nn.Parameter(row_norm.to(device=dev, dtype=dt))
        with torch.no_grad():
            self.base_layer.weight.copy_(W_res.to(device=dev, dtype=dt))
            if base.bias is not None:
                self.base_layer.bias.copy_(base.bias.detach().to(device=dev, dtype=dt))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            w_dir = self.base_layer.weight.float() + self.scaling * (self.B.float() @ self.A.float())
            denom = torch.linalg.vector_norm(w_dir.detach(), dim=1, keepdim=True).clamp_min(1e-6)
            w_eff = (self.m.float().unsqueeze(1) / denom) * w_dir
        return F.linear(x, w_eff, self.base_layer.bias)


class PiSSALinear(nn.Module):
    """PiSSA-initialised low-rank update without DoRA magnitude decoupling."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev, dt = base.weight.device, base.weight.dtype
        out_f, in_f = base.out_features, base.in_features
        self.base_layer = nn.Linear(in_f, out_f, bias=base.bias is not None,
                                    device=dev, dtype=dt)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        if dev.type == "meta":
            self.A = nn.Parameter(torch.empty(self.r, in_f, device=dev, dtype=dt))
            self.B = nn.Parameter(torch.empty(out_f, self.r, device=dev, dtype=dt))
            return
        W = base.weight.detach().float().cpu()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        A = Vh[:self.r, :].clone()
        B = U[:, :self.r] * (S[:self.r] / self.scaling).unsqueeze(0)
        W_res = W - self.scaling * (B @ A)
        digest = hashlib.sha256(W_res.contiguous().numpy().tobytes()).digest()
        self.register_buffer("pissa_res_sha256",
                             torch.tensor(list(digest), dtype=torch.uint8, device=dev))
        self.A = nn.Parameter(A.to(device=dev, dtype=dt))
        self.B = nn.Parameter(B.to(device=dev, dtype=dt))
        with torch.no_grad():
            self.base_layer.weight.copy_(W_res.to(device=dev, dtype=dt))
            if base.bias is not None:
                self.base_layer.bias.copy_(base.bias.detach().to(device=dev, dtype=dt))

    def forward(self, x):
        # Match W2's reconstruction and single GEMM. Only remove m / norm.
        with torch.autocast(x.device.type, enabled=False):
            w_dir = self.base_layer.weight.float() + self.scaling * (self.B.float() @ self.A.float())
        return F.linear(x, w_dir, self.base_layer.bias)


class DoRALinear(nn.Module):
    """DoRA with standard LoRA initialization (A kaiming, B zero, m=||W_row||)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, *, generator=None):
        super().__init__()
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev, dt = base.weight.device, base.weight.dtype
        out_f, in_f = base.out_features, base.in_features
        self.base_layer = nn.Linear(in_f, out_f, bias=base.bias is not None,
                                    device=dev, dtype=dt)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        if dev.type == "meta":
            self.A = nn.Parameter(torch.empty(self.r, in_f, device=dev, dtype=dt))
            self.B = nn.Parameter(torch.empty(out_f, self.r, device=dev, dtype=dt))
            self.m = nn.Parameter(torch.empty(out_f, device=dev, dtype=dt))
            return
        with torch.no_grad():
            self.base_layer.weight.copy_(base.weight.detach().to(device=dev, dtype=dt))
            if base.bias is not None:
                self.base_layer.bias.copy_(base.bias.detach().to(device=dev, dtype=dt))
        self.A = nn.Parameter(torch.empty(self.r, in_f, dtype=dt, device=dev))
        self.B = nn.Parameter(torch.zeros(out_f, self.r, dtype=dt, device=dev))
        # The extra random A must not shift the W2 boundary initialization.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=generator)
        row_norm = torch.linalg.vector_norm(base.weight.detach().float(), dim=1)
        self.m = nn.Parameter(row_norm.to(device=dev, dtype=dt))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            w_dir = self.base_layer.weight.float() + self.scaling * (
                self.B.float() @ self.A.float())
            denom = torch.linalg.vector_norm(
                w_dir.detach(), dim=1, keepdim=True).clamp_min(1e-6)
            w_eff = (self.m.float().unsqueeze(1) / denom) * w_dir
        return F.linear(x, w_eff, self.base_layer.bias)


class AuroRALinear(nn.Module):
    """LoRA with a zero-initialised SiLU nonlinear bottleneck (AuroRA)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        if dev.type == "meta":
            self.A = nn.Parameter(torch.empty(self.r, base.in_features, device=dev, dtype=dt))
            self.B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=dt))
            self.M = nn.Linear(self.r, self.r, bias=True, device=dev, dtype=dt)
        else:
            self.A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=dt))
            self.B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=dt))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.M = nn.Linear(self.r, self.r, bias=True, dtype=dt)
        nn.init.zeros_(self.M.weight)
        nn.init.zeros_(self.M.bias)

    def forward(self, x):
        h = F.linear(x, self.A)
        h = h + self.M(F.silu(h))
        return self.base(x) + F.linear(h, self.B) * self.scaling


class LowRankProj(nn.Module):
    """768 -> 4 -> 768 no-bias projection (6,144 params)."""

    def __init__(self, d_model: int, bottleneck: int = 4, device=None, dtype=None):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(bottleneck, d_model, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.up(self.down(x))


class DiffCrossAttnWrapper(nn.Module):
    """Wrap native Whisper cross-attention with a zero-init differential noise branch."""

    def __init__(self, base_attn: nn.Module, d_model: int, num_heads: int):
        super().__init__()
        self.base_attn = base_attn
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        p0 = next(base_attn.parameters())
        dev, dt = p0.device, p0.dtype
        self.q_noise = LowRankProj(self.d_model, 4, device=dev, dtype=dt)
        self.k_noise = LowRankProj(self.d_model, 4, device=dev, dtype=dt)
        if dev.type == "meta":
            self.lambda_h = nn.Parameter(torch.zeros(self.num_heads, device=dev, dtype=dt))
        else:
            self.lambda_h = nn.Parameter(torch.zeros(self.num_heads, dtype=dt))

    @property
    def q_proj(self):
        return self.base_attn.q_proj

    @property
    def k_proj(self):
        return self.base_attn.k_proj

    @property
    def v_proj(self):
        return self.base_attn.v_proj

    @property
    def out_proj(self):
        return self.base_attn.out_proj

    def forward(self, hidden_states, key_value_states=None, past_key_values=None,
                attention_mask=None, output_attentions=False, **kwargs):
        # Capture the original v_proj output from the single native cross-attention
        # pass; never call v_proj a second time (StopGate counts Q/K/V hook calls).
        captured = {}

        def _cap_v(_mod, _inp, out):
            captured["v"] = out

        handle = self.base_attn.v_proj.register_forward_hook(_cap_v)
        try:
            if past_key_values is not None:
                kwargs["past_key_values"] = past_key_values
            res = self.base_attn(hidden_states, key_value_states=key_value_states,
                                 attention_mask=attention_mask,
                                 output_attentions=output_attentions, **kwargs)
        finally:
            handle.remove()
        if key_value_states is None:
            return res
        v_out = captured.get("v")
        if v_out is None:
            # Native generation reuses cross K/V after prefill. Never use module-global V.
            cache = kwargs.get("cache", past_key_values)
            cross = getattr(cache, "cross_attention_cache", None)
            if cross is None:
                raise RuntimeError("cross-attention V missing from both projection and cache")
            layer = self.base_attn.layer_idx
            v = cross.layers[layer].values if hasattr(cross, "layers") else cross.value_cache[layer]
            v_out = v.transpose(1, 2).flatten(2)
        if v_out.shape != key_value_states.shape or v_out.size(0) != hidden_states.size(0):
            raise RuntimeError("cross-attention K/V shape mismatch")
        base_out = res[0] if isinstance(res, tuple) else res
        B, Tq, D = hidden_states.shape
        H = self.num_heads
        dh = self.head_dim
        Tk = int(v_out.shape[1])
        qn = self.q_noise(hidden_states).view(B, Tq, H, dh).transpose(1, 2)
        kn = self.k_noise(key_value_states).view(B, Tk, H, dh).transpose(1, 2)
        v_base = v_out.view(B, Tk, H, dh).transpose(1, 2)
        attn = torch.matmul(qn, kn.transpose(-2, -1)) / math.sqrt(dh)
        attn = torch.softmax(attn, dim=-1)
        noise_ctx = torch.matmul(attn, v_base)
        noise_ctx = noise_ctx * self.lambda_h.view(1, H, 1, 1)
        weighted = noise_ctx.transpose(1, 2).reshape(B, Tq, D)
        # Compute f(weighted) - f(0) without a second out_proj hook or bias cancellation.
        proj = self.base_attn.out_proj
        if isinstance(proj, AuroRALinear):
            h = F.linear(weighted, proj.A)
            h = h + F.linear(F.silu(h), proj.M.weight)
            corr = F.linear(weighted, proj.base.weight) + F.linear(h, proj.B) * proj.scaling
        else:
            corr = F.linear(weighted, proj.weight)
        out = base_out - corr
        if isinstance(res, tuple):
            return (out,) + res[1:]
        return out


def _inject_extras(model, *, proj: bool = True, conv: bool = True,
                   ln: bool = True) -> None:
    """Optional proj_out bypass + Conv2 bypass + unfreeze all Enc/Dec LayerNorm."""
    if proj:
        old_proj = model.proj_out
        model.proj_out = ProjOutBypass(old_proj, r=16, alpha=32.0)
    if conv:
        old_conv = model.model.encoder.conv2
        model.model.encoder.conv2 = Conv2Bypass(old_conv, r=32, alpha=64.0)
    if ln:
        for module in list(model.model.encoder.modules()) + list(model.model.decoder.modules()):
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad_(True)


def inject_wallbreaker(model, variant: str, seed: int = 42) -> dict:
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown wallbreaker variant {variant!r}")
    if v == "W1":
        _legacy_inject_variant(model, "V1")
        _inject_extras(model)
    elif v == "W2":
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, PiSSADoRALinear(old, r=8, alpha=16.0))
        _inject_extras(model)
    elif v == "W3":
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, AuroRALinear(old, r=8, alpha=16.0))
        _inject_extras(model)
        cfg = model.config
        for layer in model.model.decoder.layers:
            layer.encoder_attn = DiffCrossAttnWrapper(
                layer.encoder_attn, d_model=int(cfg.d_model),
                num_heads=int(cfg.decoder_attention_heads))
    elif v == "W2_core":
        # Attribution core: ONLY the 192 V1 linears upgraded to PiSSA+DoRA;
        # no proj_out bypass, no LayerNorm unfreeze, no Conv2 bypass.
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, PiSSADoRALinear(old, r=8, alpha=16.0))
    elif v == "W2_no_dora":
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, PiSSALinear(old, r=8, alpha=16.0))
        _inject_extras(model)
    elif v == "W2_no_pissa":
        _freeze_all(model)
        names = _target_names(model)
        dev = model.get_submodule(names[0]).weight.device
        gen = None if dev.type == "meta" else torch.Generator(device=dev).manual_seed(seed + 1)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, DoRALinear(old, r=8, alpha=16.0, generator=gen))
        _inject_extras(model)
    elif v == "W2_no_proj":
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, PiSSADoRALinear(old, r=8, alpha=16.0))
        # Consume W2's proj_out.A initialization draw without installing a head.
        ProjOutBypass(model.proj_out, r=16, alpha=32.0)
        _inject_extras(model, proj=False, conv=True, ln=True)
    elif v == "W2_no_conv_ln":
        _freeze_all(model)
        names = _target_names(model)
        for name in names:
            old = model.get_submodule(name)
            _replace_module(model, name, PiSSADoRALinear(old, r=8, alpha=16.0))
        _inject_extras(model, proj=True, conv=False, ln=False)
    # tied embedding / output head must stay frozen and tied
    try:
        proj = model.proj_out
        emb = model.model.decoder.embed_tokens
        if proj.weight is not emb.weight:
            raise RuntimeError("proj_out.weight is not tied to embed_tokens.weight")
        if proj.weight.requires_grad or emb.weight.requires_grad:
            raise RuntimeError("tied embedding/proj_out weight must stay frozen")
    except AttributeError:
        pass
    n = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if _is_small(model) and n != EXPECTED_TRAINABLE_WB[v]:
        raise AssertionError(
            f"{v}: trainable params {n} != {EXPECTED_TRAINABLE_WB[v]}")
    handle = {"variant": v, "encoder_fc2": {}, "deep_layers": (),
              "seed": int(seed), "trainable_params": n,
              "legacy": False, "wallbreaker": True}
    model._v2_handle = handle
    return handle


def assert_expected_wallbreaker_params(model, variant: str) -> int:
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown wallbreaker variant {variant!r}")
    n = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if _is_small(model) and n != EXPECTED_TRAINABLE_WB[v]:
        raise AssertionError(
            f"{v}: trainable params {n} != {EXPECTED_TRAINABLE_WB[v]}")
    return n


def _ln_param_ids(model):
    ids = set()
    for module in list(model.model.encoder.modules()) + list(model.model.decoder.modules()):
        if isinstance(module, nn.LayerNorm):
            for p in module.parameters():
                if p.requires_grad:
                    ids.add(id(p))
    return ids


def make_optimizer(model, variant: str, lr: float = WB_LR_ADAPTER,
                   weight_decay: float = WB_WD_ADAPTER,
                   ln_lr: float = WB_LR_LN, ln_weight_decay: float = WB_WD_LN,
                   betas=(0.9, 0.999)):
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown wallbreaker variant {variant!r}")
    ln_ids = _ln_param_ids(model)
    adapters, lns, seen = [], [], set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (lns if id(p) in ln_ids else adapters).append(p)
    if not adapters:
        raise RuntimeError(f"{v}: no adapter trainable parameters")
    groups = [{"params": adapters, "lr": float(lr), "weight_decay": float(weight_decay)}]
    if lns:
        groups.append({"params": lns, "lr": float(ln_lr),
                       "weight_decay": float(ln_weight_decay)})
    return torch.optim.AdamW(groups, betas=tuple(betas))
