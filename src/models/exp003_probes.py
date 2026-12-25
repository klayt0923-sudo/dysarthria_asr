"""EXP003 diagnostic probe variants F1 / F3 / X1 (all built on frozen V1).

New file; legacy src/models/exp003_adapters.py and frozen M1-M4/P1 behaviour are
untouched.  All probes keep the V1 LoRA setup (alpha/r=2, dropout=0) and stay on
the same data / deterministic per-epoch shuffle / bf16 training / FP32 eval /
strict checkpoint-restore path.

  F1 = V1 + unfreeze all Encoder LayerNorm weight/bias (+38,400 -> 3,282,432)
  F3 = F1 + unfreeze Encoder Conv1 weight/bias (+185,088 -> 3,467,520)
  X1 = V1 with decoder self_attn.{k_proj,v_proj} LoRA r=8->4 and
       decoder encoder_attn.{k_proj,v_proj} LoRA r=8->12 (strictly 3,244,032)
  X1_F1 = X1 + Encoder LayerNorm unfreeze           (3,282,432)
  X2_F1 = X2 (all 4 self_attn projections r=4, all 4 encoder_attn
          projections r=12, strictly 3,244,032) + Encoder LN unfreeze
          (3,282,432)
  X1_F3 = X1 + Encoder Conv1 + Encoder LayerNorm    (3,467,520)
  S4_C8  = V1 with decoder self_attn.{k,v} r=4 (cross stays r=8)
           strictly 3,096,576
  S8_C12 = V1 with decoder encoder_attn.{k,v} r=12 (self stays r=8)
           strictly 3,391,488
  S12_C4 = V1 with decoder self_attn.{k,v} r=12 and
           decoder encoder_attn.{k,v} r=4 (reverse equal-param control,
           strictly 3,244,032)

F1/F3 optimizers must put the unfrozen pretrained parameters (Encoder LN,
Conv1) in a separate param group with lr=1e-5, weight_decay=0.0; LoRA stays at
lr=1e-4, weight_decay=0.01.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from transformers import LogitsProcessor

from src.models.exp003_adapters import LoRALinear as _LegacyLoRALinear
from src.models.exp003_adapters import inject_variant as _legacy_inject_variant

PROBE_VARIANTS = ("F1", "F3", "X1", "X1_F1", "X2_F1", "X1_F3",
                  "S4_C8", "S8_C12", "S12_C4")
EXPECTED_TRAINABLE_PROBE = {"F1": 3282432, "F3": 3467520, "X1": 3244032,
                            "X1_F1": 3282432, "X2_F1": 3282432,
                            "X1_F3": 3467520,
                            "S4_C8": 3096576, "S8_C12": 3391488,
                            "S12_C4": 3244032}
LORA_ONLY_VARIANTS = ("X1", "S4_C8", "S8_C12", "S12_C4")
LN_VARIANTS = ("F1", "F3", "X1_F1", "X2_F1", "X1_F3")
CONV1_VARIANTS = ("F3", "X1_F3")
V1_TRAINABLE = 3244032
ENCODER_LN_PARAMS = 38400
CONV1_PARAMS = 185088


class EOSBiasLogitsProcessor(LogitsProcessor):
    """Add a constant delta to ONLY the eos token logit at every decode step.

    Returns a cloned tensor so the caller's scores are never mutated; all other
    vocabulary columns are bitwise unchanged.
    """

    def __init__(self, eos_token_id: int, delta: float):
        super().__init__()
        self.eos_token_id = int(eos_token_id)
        self.delta = float(delta)

    def __call__(self, input_ids, scores):
        if self.delta == 0.0:
            return scores
        out = scores.clone()
        out[..., self.eos_token_id] = out[..., self.eos_token_id] + self.delta
        return out


def _set_module(model, dotted: str, new: nn.Module) -> None:
    parts = dotted.split(".")
    parent = model
    for p in parts[:-1]:
        if p.isdigit():
            parent = parent[int(p)]
        else:
            parent = getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        raise ValueError("module path must end with an attribute name")
    setattr(parent, last, new)


def inject_probe(model, variant: str, seed: int = 42,
                 generator: Optional[torch.Generator] = None) -> dict:
    variant = str(variant).upper()
    if variant not in PROBE_VARIANTS:
        raise ValueError(f"unknown probe variant {variant!r}")
    handles = _legacy_inject_variant(model, "V1")
    base = model.model if hasattr(model, "model") else model
    enc = base.encoder
    dec = base.decoder
    _cfg = getattr(model, "config", None)
    _is_small = (_cfg is not None and getattr(_cfg, "d_model", None) == 768
                 and getattr(_cfg, "encoder_layers", None) == 12
                 and getattr(_cfg, "decoder_layers", None) == 12
                 and getattr(_cfg, "encoder_ffn_dim", None) == 3072
                 and getattr(_cfg, "decoder_ffn_dim", None) == 3072)
    def _replace_kv(attn_name, r_new, alpha_new, tag):
        for layer in dec.layers:
            attn = getattr(layer, attn_name)
            for nm in ("k_proj", "v_proj"):
                old = getattr(attn, nm)
                base_lin = getattr(old, "base", None)
                if base_lin is None:
                    raise RuntimeError(f"{tag}: {attn_name}.{nm} has no base linear")
                new = _LegacyLoRALinear(base_lin, r=r_new, alpha=alpha_new,
                                        dropout=0.0)
                setattr(attn, nm, new)

    if variant in ("X1", "X1_F1", "X1_F3"):
        for i, layer in enumerate(dec.layers):
            for attn_name, r_new, alpha_new in (("self_attn", 4, 8.0),
                                                ("encoder_attn", 12, 24.0)):
                attn = getattr(layer, attn_name)
                for nm in ("k_proj", "v_proj"):
                    old = getattr(attn, nm)
                    base_lin = getattr(old, "base", None)
                    if base_lin is None:
                        raise RuntimeError(f"X1: {attn_name}.{nm} has no base linear")
                    new = _LegacyLoRALinear(base_lin, r=r_new, alpha=alpha_new,
                                            dropout=0.0)
                    setattr(attn, nm, new)
    elif variant == "S4_C8":
        _replace_kv("self_attn", 4, 8.0, "S4_C8")
    elif variant == "S8_C12":
        _replace_kv("encoder_attn", 12, 24.0, "S8_C12")
    elif variant == "S12_C4":
        _replace_kv("self_attn", 12, 24.0, "S12_C4")
        _replace_kv("encoder_attn", 4, 8.0, "S12_C4")
    elif variant == "X2_F1":
        for i, layer in enumerate(dec.layers):
            for attn_name, projections, r_new, alpha_new in (
                    ("self_attn", ("q_proj", "k_proj", "v_proj", "out_proj"), 4, 8.0),
                    ("encoder_attn", ("q_proj", "k_proj", "v_proj", "out_proj"), 12, 24.0)):
                attn = getattr(layer, attn_name)
                for nm in projections:
                    old = getattr(attn, nm)
                    base_lin = getattr(old, "base", None)
                    if base_lin is None:
                        raise RuntimeError(f"X2: {attn_name}.{nm} has no base linear")
                    new = _LegacyLoRALinear(base_lin, r=r_new, alpha=alpha_new,
                                            dropout=0.0)
                    setattr(attn, nm, new)
    if variant in LN_VARIANTS:
        unfrozen = 0
        for _name, mod in enc.named_modules():
            if isinstance(mod, nn.LayerNorm):
                for p in mod.parameters():
                    if not p.requires_grad:
                        p.requires_grad_(True)
                        unfrozen += p.numel()
        if variant in CONV1_VARIANTS:
            for p in enc.conv1.parameters():
                if not p.requires_grad:
                    p.requires_grad_(True)
                    unfrozen += p.numel()
        if _is_small:
            want = ENCODER_LN_PARAMS
            if variant in CONV1_VARIANTS:
                want += CONV1_PARAMS
            if unfrozen != want:
                raise AssertionError(
                    f"{variant}: unfrozen encoder params {unfrozen} != {want}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if _is_small and int(n) != EXPECTED_TRAINABLE_PROBE[variant]:
        raise AssertionError(
            f"{variant}: trainable params {n} != {EXPECTED_TRAINABLE_PROBE[variant]}")
    handle = {"variant": variant, "encoder_fc2": {}, "deep_layers": (),
              "seed": int(seed), "trainable_params": int(n), "legacy": False,
              "probe": True, "base_variant": "V1", "legacy_handle": handles}
    model._v2_handle = handle
    return handle


def assert_expected_probe_params(model, variant: str) -> int:
    variant = str(variant).upper()
    if variant not in EXPECTED_TRAINABLE_PROBE:
        raise ValueError(f"unknown probe variant {variant!r}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "config", None)
    is_small = (cfg is not None and getattr(cfg, "d_model", None) == 768
                and getattr(cfg, "encoder_layers", None) == 12
                and getattr(cfg, "decoder_layers", None) == 12
                and getattr(cfg, "encoder_ffn_dim", None) == 3072
                and getattr(cfg, "decoder_ffn_dim", None) == 3072)
    if is_small and int(n) != EXPECTED_TRAINABLE_PROBE[variant]:
        raise AssertionError(
            f"{variant}: trainable params {n} != {EXPECTED_TRAINABLE_PROBE[variant]}")
    return int(n)


def probe_param_groups(model, variant: str, lora_lr: float = 1e-4,
                       lora_wd: float = 0.01, pretrained_lr: float = 1e-5,
                       pretrained_wd: float = 0.0) -> list:
    variant = str(variant).upper()
    lora, pre = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora if "lora_" in n else pre).append(p)
    if not lora:
        raise RuntimeError(f"{variant}: no trainable LoRA parameters")
    if variant in LORA_ONLY_VARIANTS:
        if pre:
            raise RuntimeError(f"{variant}: unexpected unfrozen pretrained params {len(pre)}")
        return [{"params": lora, "lr": float(lora_lr), "weight_decay": float(lora_wd)}]
    if not pre:
        raise RuntimeError(f"{variant}: no unfrozen pretrained parameters")
    return [
        {"params": lora, "lr": float(lora_lr), "weight_decay": float(lora_wd)},
        {"params": pre, "lr": float(pretrained_lr),
         "weight_decay": float(pretrained_wd)},
    ]


def make_optimizer(model, variant: str, lr: float = 1e-4, weight_decay: float = 0.01,
                   pretrained_lr: float = 1e-5, pretrained_wd: float = 0.0,
                   betas=(0.9, 0.999)):
    groups = probe_param_groups(model, variant, lora_lr=lr, lora_wd=weight_decay,
                                pretrained_lr=pretrained_lr,
                                pretrained_wd=pretrained_wd)
    return torch.optim.AdamW(groups, lr=float(lr), betas=tuple(betas))
