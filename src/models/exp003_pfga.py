"""EXP003 P1 — 1D Peripheral Frequency Gating Adapter (1D-PFGA), 独立新文件。

底座：冻结 whisper-small.en + LoRA (alpha/r=2, dropout=0)：
  * Enc/Dec 全部 attention q/k/v/o: r=8  (1,769,472)
  * Dec 全部 12 层 FFN fc1/fc2: r=8      (737,280)
  * Enc 全部 12 层 FFN fc1/fc2: r=4      (368,640)
Encoder 每层 FFN 输出并联 1D-PFGA（每层 25,955；12 层 311,460）：
  LN2(x) -> down_proj(768->16) -> 向量化边界复制 (clamped_idx gather)
  -> FP32 物理动力学门控 (grad/lap/std -> cue_ln -> freq_gate -> softmax alpha)
  -> 多尺度 replicate-pad 外围减中心 depthwise conv (k=7/15/27 + center k=3)
  -> beta 零初始化通道调制 -> pw_mix + GELU -> up_proj(16->768, 零初始化)
  -> valid_mask 掩码后并联加回该层 FFN 输出。
P1 总可训练参数硬断言 3,186,852。不触发 MoE 塌缩判定。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.exp003_v2_adapters import (get_ctx, valid_frame_mask_from_samples,
                                          v2_forward)

VARIANTS_P1 = ("P1",)
EXPECTED_TRAINABLE_P1 = 3186852
PFGA_PER_LAYER = 25955
PFGA_LAYERS = 12
KERNEL_SIZES = (7, 15, 27)
N_SCALES = 3
BOTTLENECK = 16


def _init_uniform(t: torch.Tensor, bound: float, generator: Optional[torch.Generator]):
    if t.is_meta:
        return t
    with torch.no_grad():
        if generator is not None:
            t.uniform_(-bound, bound, generator=generator)
        else:
            t.uniform_(-bound, bound)
    return t


class PFGALoRALinear(nn.Module):
    """y = base(x) + scaling * (x A^T) B^T ; alpha/r=2, B zero, A uniform."""

    def __init__(self, base: nn.Linear, r: int, alpha: float,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        for p in base.parameters():
            p.requires_grad_(False)
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=dev))
        _init_uniform(self.lora_A, 1.0 / math.sqrt(self.in_features), generator)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling


class PFGAFC1(nn.Module):
    """Encoder fc1 (LoRA r=4) that remembers its input h = LN2(x)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        self.lora = PFGALoRALinear(base, r, alpha, generator)
        self.holder = {}

    def forward(self, x):
        self.holder["h"] = x
        return self.lora(x)


class PFGA1D(nn.Module):
    def __init__(self, hidden_dim: int = 768, bottleneck: int = BOTTLENECK,
                 n_scales: int = N_SCALES, kernel_sizes=KERNEL_SIZES,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.C = int(bottleneck)
        self.n_scales = int(n_scales)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        dev = None
        # down_proj: Kaiming( a=sqrt(5) ) == U(-1/sqrt(fan_in), +1/sqrt(fan_in))
        self.down_proj = nn.Linear(self.hidden_dim, self.C, bias=False)
        _init_uniform(self.down_proj.weight, 1.0 / math.sqrt(self.hidden_dim), generator)
        # FP32 dynamics gate: LayerNorm(48) -> Linear(48,3,bias) small random std 0.01
        self.cue_ln = nn.LayerNorm(3 * self.C)
        if not self.cue_ln.weight.is_meta:
            with torch.no_grad():
                self.cue_ln.weight.fill_(1.0)
                self.cue_ln.bias.zero_()
        self.freq_gate = nn.Linear(3 * self.C, self.n_scales, bias=True)
        if not self.freq_gate.weight.is_meta:
            with torch.no_grad():
                if generator is not None:
                    self.freq_gate.weight.normal_(0.0, 0.01, generator=generator)
                else:
                    self.freq_gate.weight.normal_(0.0, 0.01)
                self.freq_gate.bias.zero_()
        # depthwise 1D convolutions (groups=16, bias=False)
        self.center_conv = nn.Conv1d(self.C, self.C, 3, groups=self.C, bias=False)
        self.periph_convs = nn.ModuleList(
            [nn.Conv1d(self.C, self.C, k, groups=self.C, bias=False)
             for k in self.kernel_sizes])
        for conv in [self.center_conv] + list(self.periph_convs):
            fan_in = conv.weight.shape[-1]  # in_channels/groups * kernel
            _init_uniform(conv.weight, 1.0 / math.sqrt(max(1, fan_in)), generator)
        # channel modulation beta: zero init (3,16,1)
        self.beta = nn.Parameter(torch.zeros(self.n_scales, self.C, 1))
        # 1x1 mixing + zero-init up projection
        self.pw_mix = nn.Linear(self.C, self.C, bias=False)
        _init_uniform(self.pw_mix.weight, 1.0 / math.sqrt(self.C), generator)
        self.up_proj = nn.Linear(self.C, self.hidden_dim, bias=False)
        if not self.up_proj.weight.is_meta:
            with torch.no_grad():
                self.up_proj.weight.zero_()
        self.layer_key = "L?"
        self.last_alpha = None
        self.last_h_rep = None
        self.last_residual = None

    # ------------------------------------------------------------------ core
    def _gather_rep(self, h: torch.Tensor):
        """down_proj -> [B,16,T] then vectorised boundary replication via
        clamped_idx = minimum(arange(T), clamp(valid_lens - 1, min=0))."""
        B, T, _ = h.shape
        ctx = get_ctx() or {}
        mask = ctx.get("valid_mask")
        if mask is not None:
            mask = mask.to(device=h.device, dtype=torch.bool)
            if mask.shape[0] != B or mask.shape[1] != T:
                raise RuntimeError(
                    f"PFGA valid_mask shape {tuple(mask.shape)} != {(B, T)}")
            # valid frames must be a contiguous prefix (no 1 after a 0)
            if bool((mask[:, 1:] & (~mask[:, :-1])).any()):
                raise RuntimeError(
                    "PFGA valid_mask must be a contiguous prefix per utterance")
            valid_lens = mask.sum(dim=1).to(torch.long)
        else:
            valid_lens = torch.full((B,), T, dtype=torch.long, device=h.device)
        dev_type = "cuda" if h.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            hf = h.float()
            h_down = F.linear(hf, self.down_proj.weight.float())  # (B,T,C)
            h_down = h_down.transpose(1, 2).contiguous()          # (B,C,T)
            idx = torch.arange(T, device=h.device, dtype=torch.long).unsqueeze(0).expand(B, T)
            last = torch.clamp(valid_lens - 1, min=0).unsqueeze(1).expand(B, T)
            clamped = torch.minimum(idx, last)                    # (B,T)
            gather_idx = clamped.unsqueeze(1).expand(B, self.C, T)
            h_rep = torch.gather(h_down, 2, gather_idx)           # (B,C,T) fp32
        return h_rep, valid_lens, mask

    def _fp32_alpha(self, h_rep: torch.Tensor) -> torch.Tensor:
        """FP32 physical dynamics gate: grad_t / lap_t / std_t -> cue_ln ->
        freq_gate -> softmax alpha (B,T,3), computed with autocast disabled."""
        dev_type = "cuda" if h_rep.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            h_cue = h_rep.detach().float()                        # (B,C,T) fp32
            p1 = F.pad(h_cue, (1, 1), mode="replicate")
            grad_t = 0.5 * (p1[:, :, 2:] - p1[:, :, :-2]).abs()  # first-order velocity
            lap_t = (p1[:, :, 2:] - 2.0 * h_cue + p1[:, :, :-2]).abs()  # acceleration
            p2 = F.pad(h_cue, (2, 2), mode="replicate")
            mean5 = F.avg_pool1d(p2, kernel_size=5, stride=1, padding=0)
            mean5_sq = F.avg_pool1d(p2 * p2, kernel_size=5, stride=1, padding=0)
            std_t = torch.sqrt(torch.clamp(mean5_sq - mean5 * mean5, min=0.0) + 1e-6)
            cues = torch.cat([grad_t, lap_t, std_t], dim=1)      # (B,3C,T)
            cues = cues.transpose(1, 2).contiguous()              # (B,T,3C)
            cue = self.cue_ln(cues)                               # fp32
            logits = self.freq_gate(cue)                          # fp32
            alpha = torch.softmax(logits, dim=-1)                 # (B,T,3) fp32
        return alpha

    @staticmethod
    def _cyclic_shift_alpha(alpha: torch.Tensor, valid_lens: torch.Tensor) -> torch.Tensor:
        B, T, S = alpha.shape
        out = torch.zeros_like(alpha)
        for b in range(B):
            L = int(min(max(int(valid_lens[b].item()), 0), T))
            if L <= 0:
                continue
            out[b, :L] = torch.roll(alpha[b, :L], L // 2, dims=0)
        return out

    # --------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor):
        ctx = get_ctx() or {}
        mode = ctx.get("intervention")
        stats = ctx.get("stats")
        B, T, _ = h.shape
        h_rep, valid_lens, mask = self._gather_rep(h)
        alpha = self._fp32_alpha(h_rep)
        if mode == "B":
            alpha = torch.full_like(alpha, 1.0 / float(self.n_scales))
        elif mode == "D":
            alpha = self._cyclic_shift_alpha(alpha, valid_lens)
        dev_type = "cuda" if h.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            center_pad = F.pad(h_rep, (1, 1), mode="replicate")
            center = self.center_conv(center_pad)                 # (B,C,T)
            alpha_t = alpha.transpose(1, 2)                       # (B,3,T) fp32
            agg = torch.zeros_like(center)
            for m, conv in enumerate(self.periph_convs):
                pad = conv.kernel_size[0] // 2
                periph = conv(F.pad(h_rep, (pad, pad), mode="replicate"))
                mod = torch.tanh(self.beta[m]).unsqueeze(0)       # (1,C,1)
                agg = agg + alpha_t[:, m:m + 1, :] * (periph - mod * center)
            mixed = F.gelu(self.pw_mix(agg.transpose(1, 2)))      # (B,T,C)
            resid = self.up_proj(mixed)                           # (B,T,hidden) fp32
            if mode == "C":
                resid = torch.zeros_like(resid)
            if mask is not None:
                resid = resid * mask.unsqueeze(-1).to(resid.dtype)
            self.last_alpha = alpha.detach()
            self.last_h_rep = h_rep.detach()
            self.last_residual = resid.detach()
            if stats is not None:
                st = stats.setdefault(self.layer_key, {
                    "layer": self.layer_key, "n_frames": 0,
                    "alpha_sum": [0.0] * self.n_scales,
                    "alpha_sq_sum": [0.0] * self.n_scales,
                    "tanh_beta_mean": [0.0] * self.n_scales,
                    "resid_norm_sum": 0.0, "resid_norm_count": 0})
                if mask is not None:
                    av = alpha[mask]
                    rn = torch.linalg.vector_norm(
                        resid.reshape(-1, self.hidden_dim).float(), dim=-1)[mask.reshape(-1)]
                else:
                    av = alpha.reshape(-1, self.n_scales)
                    rn = torch.linalg.vector_norm(
                        resid.reshape(-1, self.hidden_dim).float(), dim=-1)
                av = av.detach().float().cpu()
                n = int(av.shape[0])
                st["n_frames"] += n
                for s in range(self.n_scales):
                    st["alpha_sum"][s] += float(av[:, s].sum().item())
                    st["alpha_sq_sum"][s] += float((av[:, s] * av[:, s]).sum().item())
                    st["tanh_beta_mean"][s] = float(
                        torch.tanh(self.beta[s].detach().float()).mean().item())
                rn = rn.detach().float().cpu()
                st["resid_norm_sum"] += float(rn.sum().item())
                st["resid_norm_count"] += int(rn.numel())
        return resid, alpha, valid_lens


class PFGAEncFC2(nn.Module):
    """Encoder fc2 wrapper: lora_fc2(z) + 1D-PFGA(LN2(x)) in parallel."""

    def __init__(self, lora: PFGALoRALinear, pfga: PFGA1D, holder: dict,
                 layer_key: str):
        super().__init__()
        self.lora = lora
        self.pfga = pfga
        self.holder = holder
        self.layer_key = layer_key

    def forward(self, z):
        out = self.lora(z)
        h = self.holder.get("h")
        if h is None:
            raise RuntimeError(
                "PFGAEncFC2.forward called before its fc1: holder h missing")
        resid, _alpha, _vl = self.pfga(h)
        if resid.shape[:2] != out.shape[:2]:
            raise RuntimeError(f"PFGA shape {tuple(resid.shape)} vs fc2 {tuple(out.shape)}")
        return out + resid.to(out.dtype)


# ---------------------------------------------------------------------------
# injection / parameter assertion / strict state helpers
# ---------------------------------------------------------------------------
def inject_pfga(model, seed: int = 42, generator: Optional[torch.Generator] = None) -> dict:
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed) * 7919 + 29)
    for p in model.parameters():
        p.requires_grad_(False)
    base = model.model if hasattr(model, "model") else model
    enc = base.encoder
    dec = base.decoder
    pfga_layers = {}
    for i, layer in enumerate(enc.layers):
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(layer.self_attn, name,
                    PFGALoRALinear(getattr(layer.self_attn, name), 8, 16, generator))
        old_fc1, old_fc2 = layer.fc1, layer.fc2
        key = f"L{i}"
        fc1 = PFGAFC1(old_fc1, 4, 8, generator)
        pfga = PFGA1D(hidden_dim=old_fc1.in_features, generator=generator)
        pfga.layer_key = key
        lora_fc2 = PFGALoRALinear(old_fc2, 4, 8, generator)
        layer.fc1 = fc1
        layer.fc2 = PFGAEncFC2(lora_fc2, pfga, fc1.holder, key)
        pfga_layers[key] = pfga
    for layer in dec.layers:
        for attn_name in ("self_attn", "encoder_attn"):
            attn = getattr(layer, attn_name)
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(attn, name,
                        PFGALoRALinear(getattr(attn, name), 8, 16, generator))
        layer.fc1 = PFGALoRALinear(layer.fc1, 8, 16, generator)
        layer.fc2 = PFGALoRALinear(layer.fc2, 8, 16, generator)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    handle = {"variant": "P1", "encoder_fc2": {}, "pfga_layers": pfga_layers,
              "deep_layers": (), "seed": int(seed), "trainable_params": int(n),
              "legacy": False, "pfga": True}
    model._v2_handle = handle
    return handle


def assert_expected_pfga_params(model) -> int:
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "config", None)
    is_small = (cfg is not None and getattr(cfg, "d_model", None) == 768
                and getattr(cfg, "encoder_layers", None) == 12
                and getattr(cfg, "decoder_layers", None) == 12
                and getattr(cfg, "encoder_ffn_dim", None) == 3072
                and getattr(cfg, "decoder_ffn_dim", None) == 3072)
    if is_small and int(n) != EXPECTED_TRAINABLE_P1:
        raise AssertionError(f"P1 trainable params {n} != {EXPECTED_TRAINABLE_P1}")
    return int(n)


def pfga_param_breakdown(model) -> dict:
    out = {"attn_lora": 0, "decoder_ffn_lora": 0, "encoder_ffn_lora": 0,
           "pfga": 0, "other": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        c = int(p.numel())
        if "self_attn" in name or "encoder_attn" in name:
            out["attn_lora"] += c
        elif "decoder.layers" in name and (".fc1" in name or ".fc2" in name):
            out["decoder_ffn_lora"] += c
        elif "encoder.layers" in name and ".pfga" in name:
            out["pfga"] += c
        elif "encoder.layers" in name and (".fc1" in name or ".fc2" in name):
            out["encoder_ffn_lora"] += c
        else:
            out["other"] += c
    return out


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------
def summarize_pfga_stats(stats: dict) -> dict:
    def _key(x):
        try:
            return int(str(x).replace("L", ""))
        except Exception:
            return 999
    out = {}
    for lk in sorted(stats or {}, key=_key):
        st = stats[lk]
        n = int(st.get("n_frames", 0))
        am, ast = [], []
        for s in range(N_SCALES):
            mean = float(st["alpha_sum"][s]) / max(1, n)
            var = max(0.0, float(st["alpha_sq_sum"][s]) / max(1, n) - mean * mean)
            am.append(round(mean, 6))
            ast.append(round(var ** 0.5, 6))
        rc = max(1, int(st.get("resid_norm_count", 0)))
        out[lk] = {
            "layer": lk,
            "n_valid_frames": n,
            "alpha_mean": am,
            "alpha_std": ast,
            "tanh_beta_mean": [round(float(x), 6) for x in st.get("tanh_beta_mean", [0.0] * N_SCALES)],
            "pfga_residual_norm": round(float(st.get("resid_norm_sum", 0.0)) / rc, 6),
        }
    return out


def telemetry_pass(model, val_items, device: str, max_batch: int = 8,
                   intervention=None) -> dict:
    """FP32 telemetry pass over val_items (records alpha/beta/residual stats on
    valid frames only).  Restores incoming train/eval mode."""
    was_training = model.training
    model.eval()
    stats = {}
    try:
        with torch.no_grad():
            for i in range(0, len(val_items), max_batch):
                sub = val_items[i:i + max_batch]
                feats = torch.stack([it["features"] for it in sub]).to(device)
                lens = [it["labels"] for it in sub]
                mx = max(len(x) for x in lens)
                lab = torch.full((len(lens), mx), -100, dtype=torch.long)
                for j, s in enumerate(lens):
                    lab[j, :len(s)] = torch.tensor(s, dtype=torch.long)
                lab = lab.to(device)
                mask = valid_frame_mask_from_samples(
                    [it["sample_count"] for it in sub], 1500).to(device)
                with v2_forward(valid_mask=mask, intervention=intervention, stats=stats):
                    model(input_features=feats, labels=lab)
        return summarize_pfga_stats(stats)
    finally:
        model.train(was_training)
