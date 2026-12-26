"""EXP003 localization-surgery probes (new independent file; frozen variants untouched).

Variants:
  B3_d1       full fine-tune all params (Encoder+Decoder+tied head), lr=1e-5 wd=0.01
  FT_EncOnly  only Encoder unfrozen; Decoder + proj_out strictly frozen (tied weight frozen)
  FT_DecOnly  only Decoder + proj_out unfrozen; Encoder strictly frozen; tied weight deduped
  V1_r32      V1 target modules (all attn q/k/v/o + FFN fc1/fc2) with LoRA r=32 alpha=64
              (alpha/r=2, dropout=0) -> strictly 12,976,128 trainable
  V1_p8       exact V1 model (3,244,032) with patience relaxed to 8 in the D1 entry
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.models.exp003_adapters import (
    LoRALinear as _LegacyLoRALinear,
    V1_TARGETS,
    inject_variant as _legacy_inject_variant,
)

LOC_PROBE_VARIANTS = ("B3_d1", "FT_EncOnly", "FT_DecOnly", "V1_r32", "V1_p8")
_CANON = {v.upper(): v for v in LOC_PROBE_VARIANTS}
EXPECTED_TRAINABLE_LOC = {
    "B3_d1": 241734912,
    "FT_EncOnly": 88154112,
    "FT_DecOnly": 153580800,
    "V1_r32": 12976128,
    "V1_p8": 3244032,
}
FULL_FT_VARIANTS = ("B3_d1", "FT_EncOnly", "FT_DecOnly")
FULL_FT_LR = 1e-5
FULL_FT_WD = 0.01


def canonical_variant(variant) -> Optional[str]:
    return _CANON.get(str(variant).upper())


def _is_small(model) -> bool:
    cfg = getattr(model, "config", None)
    return (cfg is not None and getattr(cfg, "d_model", None) == 768
            and getattr(cfg, "encoder_layers", None) == 12
            and getattr(cfg, "decoder_layers", None) == 12
            and getattr(cfg, "encoder_ffn_dim", None) == 3072
            and getattr(cfg, "decoder_ffn_dim", None) == 3072)


def _set_requires(parameters, flag: bool) -> None:
    for p in parameters:
        p.requires_grad_(bool(flag))


def _replace_module(model, dotted: str, new: nn.Module) -> None:
    parent_name, attr = dotted.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    setattr(parent, attr, new)


def unique_trainable_parameters(model) -> list:
    seen = set()
    out = []
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def inject_loc_probe(model, variant: str, seed: int = 42,
                     generator: Optional[torch.Generator] = None) -> dict:
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown loc probe variant {variant!r}")
    base = model.model if hasattr(model, "model") else model
    enc = getattr(base, "encoder", None)
    dec = getattr(base, "decoder", None)
    proj = getattr(model, "proj_out", None)
    if enc is None or dec is None or proj is None:
        raise RuntimeError("model missing encoder/decoder/proj_out")

    if v == "B3_d1":
        _set_requires(model.parameters(), True)
    elif v == "FT_EncOnly":
        _set_requires(model.parameters(), False)
        _set_requires(enc.parameters(), True)
        _set_requires(dec.parameters(), False)
        _set_requires(proj.parameters(), False)
    elif v == "FT_DecOnly":
        _set_requires(model.parameters(), False)
        _set_requires(enc.parameters(), False)
        _set_requires(dec.parameters(), True)
        _set_requires(proj.parameters(), True)
    elif v == "V1_r32":
        _set_requires(model.parameters(), False)
        targets = []
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in V1_TARGETS:
                targets.append(name)
        for name in targets:
            old = model.get_submodule(name)
            new = _LegacyLoRALinear(old, r=32, alpha=64.0, dropout=0.0)
            _replace_module(model, name, new)
        for n, p in model.named_parameters():
            p.requires_grad_(("lora_A" in n or "lora_B" in n))
    elif v == "V1_p8":
        _legacy_inject_variant(model, "V1")
        for n, p in model.named_parameters():
            p.requires_grad_(("lora_A" in n or "lora_B" in n))

    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if _is_small(model) and int(n) != EXPECTED_TRAINABLE_LOC[v]:
        raise AssertionError(
            f"{v}: trainable params {n} != {EXPECTED_TRAINABLE_LOC[v]}")
    handle = {"variant": v, "encoder_fc2": {}, "deep_layers": (),
              "seed": int(seed), "trainable_params": int(n),
              "legacy": False, "loc_probe": True}
    model._v2_handle = handle
    return handle


def assert_expected_loc_params(model, variant: str) -> int:
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown loc probe variant {variant!r}")
    n = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if _is_small(model) and n != EXPECTED_TRAINABLE_LOC[v]:
        raise AssertionError(
            f"{v}: trainable params {n} != {EXPECTED_TRAINABLE_LOC[v]}")
    return n


def make_optimizer(model, variant: str, lr: float = 1e-4,
                   weight_decay: float = 0.01, betas=(0.9, 0.999)):
    v = canonical_variant(variant)
    if v is None:
        raise ValueError(f"unknown loc probe variant {variant!r}")
    params = unique_trainable_parameters(model)
    if not params:
        raise RuntimeError(f"{v}: no trainable parameters")
    if v in FULL_FT_VARIANTS:
        return torch.optim.AdamW(params, lr=float(FULL_FT_LR),
                                 betas=tuple(betas),
                                 weight_decay=float(FULL_FT_WD))
    # V1_r32 / V1_p8 keep the frozen d1 LoRA optimizer hyper-parameters
    return torch.optim.AdamW(params, lr=float(lr), betas=tuple(betas),
                             weight_decay=float(weight_decay))
