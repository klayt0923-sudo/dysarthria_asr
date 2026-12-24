"""EXP003 v2.0 adapters — frozen whisper-small.en base + revised M1–M4 routing.

New file (v0.x exp003_adapters.py is untouched).  Design summary (SPEC v2.0):
  * all LoRA alpha/r = 2, dropout = 0; B matrices zero-initialised.
  * attn (encoder self + decoder self + decoder cross) q/k/v/o: r = 8.
  * decoder FFN fc1/fc2: r = 8.
  * encoder FFN layers 0..7 fc1/fc2: r = 8.
  * encoder FFN layers 8..11 fc1: shared r = 4.
    encoder FFN layers 8..11 fc2: shared r = 4 + K=4 parallel experts (r = 2 each).
  * routers Linear(hidden, 4, bias=True) on encoder layers 8..11 (M1..M4);
    gates  Linear(hidden, 1, bias=True) on encoder layers 8..11 (M3, M4 only, zero init).
  * dynamic_bias: FP32 persistent buffer (4,) per deep layer, updated only by the
    engine after a *successful* optimizer step for M2/M3.
  * all router/gate/top-2/softmax/sigmoid/bias/statistics maths run in FP32.
  * h = LN_ffn(x).detach() is the router/gate input; expert residual is masked by
    the P0-1 valid-frame mask and multiplied by g * sum_k p_k E_k(z).
"""
from __future__ import annotations

import contextlib
import contextvars
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fp32_eval(fn, x):
    """Run router/gate strictly in FP32 even inside an autocast region."""
    if x.is_cuda:
        with torch.autocast("cuda", enabled=False):
            return fn(x).float()
    return fn(x).float()

VARIANTS_V2 = ("V1", "M1", "M2", "M3", "M4")
EXPECTED_TRAINABLE = {"V1": 3244032, "M1": 3256336, "M2": 3256336,
                      "M3": 3259412, "M4": 3259412}
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")
DEEP_DEFAULT = (8, 9, 10, 11)
N_EXPERTS = 4
TOP_K = 2
COMBO_KEYS = ("0,1", "0,2", "0,3", "1,2", "1,3", "2,3")


# ---------------------------------------------------------------------------
# P0-1 valid-frame mask
# ---------------------------------------------------------------------------
def valid_frame_mask_from_samples(sample_counts, total_frames: int = 1500,
                                  hop_length: int = 160) -> torch.Tensor:
    """Encoder-frame valid mask from real audio sample counts (ceil formulas).

    mel_frames = ceil(samples / hop); Whisper conv1 (stride 1, pad 1, k 3) keeps
    the length and conv2 (stride 2, pad 1, k 3) gives ceil(mel_frames / 2)
    encoder frames.  Frames beyond that are tail zero-padding -> mask 0.
    Silence *inside* the real duration stays valid (mask = 1).
    """
    counts = [int(x) for x in sample_counts]
    if isinstance(sample_counts, torch.Tensor):
        counts = [int(x) for x in sample_counts.flatten().tolist()]
    mask = torch.zeros((len(counts), int(total_frames)), dtype=torch.bool)
    for i, n in enumerate(counts):
        n = max(0, n)
        mel = (n + hop_length - 1) // hop_length if n > 0 else 0
        enc = (mel + 1) // 2
        enc = min(int(total_frames), enc)
        if enc > 0:
            mask[i, :enc] = True
    return mask


# ---------------------------------------------------------------------------
# forward context (valid mask / interventions / stats / route counters)
# ---------------------------------------------------------------------------
_CTX: contextvars.ContextVar = contextvars.ContextVar("exp003_v2_ctx", default=None)


def get_ctx():
    return _CTX.get()


@contextlib.contextmanager
def v2_forward(valid_mask: Optional[torch.Tensor] = None, intervention: Optional[str] = None,
               stats: Optional[dict] = None, routes: Optional[dict] = None):
    """Install the context read by the injected encoder layers."""
    ctx = {"valid_mask": valid_mask, "intervention": intervention,
           "stats": stats, "routes": routes}
    token = _CTX.set(ctx)
    try:
        yield ctx
    finally:
        _CTX.reset(token)


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
def _uniform_(t: torch.Tensor, bound: float, generator: Optional[torch.Generator]):
    if t.is_meta:
        return t
    with torch.no_grad():
        if generator is not None:
            t.uniform_(-bound, bound, generator=generator)
        else:
            t.uniform_(-bound, bound)
    return t


class LoRALinear(nn.Module):
    """y = base(x) + scaling * (x A^T) B^T ; alpha/r = 2, B zero, A uniform."""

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
        _uniform_(self.lora_A, 1.0 / math.sqrt(self.in_features), generator)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling


class FC1WithHolder(nn.Module):
    """Encoder deep-layer fc1 (shared LoRA r=4) that remembers h=LN_ffn(x).detach()."""

    def __init__(self, base: nn.Linear, r: int, alpha: float,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        self.lora = LoRALinear(base, r, alpha, generator)
        self.holder = {}

    def forward(self, x):
        self.holder["h"] = x.detach()
        return self.lora(x)


# ---------------------------------------------------------------------------
# encoder deep-layer fc2: shared LoRA + K=4 experts + router (+ gate)
# ---------------------------------------------------------------------------
class ExpertFC2(nn.Module):
    def __init__(self, base: nn.Linear, variant: str, generator: Optional[torch.Generator],
                 hidden_dim: int, n_experts: int = N_EXPERTS, r_shared: int = 4,
                 r_expert: int = 2, gamma: float = 1e-3):
        super().__init__()
        assert variant in VARIANTS_V2, variant
        for p in base.parameters():
            p.requires_grad_(False)
        self.base = base
        self.variant = variant
        self.hidden_dim = int(hidden_dim)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.n_experts = int(n_experts)
        self.K = int(n_experts)
        self.r_shared = int(r_shared)
        self.r_expert = int(r_expert)
        self.shared_scale = 2.0      # alpha/r = 2
        self.expert_scale = 2.0
        self.gamma = float(gamma)
        dev = base.weight.device
        self.shared_A = nn.Parameter(torch.empty(r_shared, self.in_features, device=dev))
        self.shared_B = nn.Parameter(torch.zeros(self.out_features, r_shared, device=dev))
        _uniform_(self.shared_A, 1.0 / math.sqrt(self.in_features), generator)
        self.expert_A = nn.Parameter(torch.empty(self.K, r_expert, self.in_features, device=dev))
        self.expert_B = nn.Parameter(torch.zeros(self.K, self.out_features, r_expert, device=dev))
        for k in range(self.K):
            _uniform_(self.expert_A[k], 1.0 / math.sqrt(self.in_features), generator)
        self.holder = {}
        self._layer_key = "encoder.L?"
        self.has_router = variant != "V1"
        self.has_gate = variant in ("M3", "M4")
        self.register_buffer("dynamic_bias", torch.zeros(self.K, dtype=torch.float32, device=dev))
        if self.has_router:
            self.router = nn.Linear(self.hidden_dim, self.K, bias=True, device=dev)
            if not self.router.weight.is_meta:
                with torch.no_grad():
                    if generator is not None:
                        self.router.weight.normal_(0.0, 0.01, generator=generator)
                    else:
                        self.router.weight.normal_(0.0, 0.01)
                    self.router.bias.zero_()
        else:
            self.router = None
        if self.has_gate:
            self.gate = nn.Linear(self.hidden_dim, 1, bias=True, device=dev)
            if not self.gate.weight.is_meta:
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.bias.zero_()
        else:
            self.gate = None

    # -- fp32 weighting helpers -------------------------------------------
    def _weights(self, h32: torch.Tensor, mask: Optional[torch.Tensor], ctx):
        """Return (weights (B,T,K) fp32, g (B,T) fp32, top2 idx (B,T,2) or None)."""
        B, T, _ = h32.shape
        dtype = h32.dtype
        if not self.has_router:
            w = torch.zeros(B, T, self.K, dtype=torch.float32, device=h32.device)
            g = torch.full((B, T), 0.5, dtype=torch.float32, device=h32.device)
            return w, g, None
        logits = _fp32_eval(self.router, h32)
        if self.variant == "M4":
            weights = torch.softmax(logits, dim=-1)
            top2 = torch.topk(logits, k=TOP_K, dim=-1).indices
        else:
            bias = self.dynamic_bias.to(torch.float32).to(h32.device)
            top2 = torch.topk(logits + bias, k=TOP_K, dim=-1).indices
            sel = torch.gather(logits, -1, top2)
            p2 = torch.softmax(sel, dim=-1)
            weights = torch.zeros_like(logits)
            weights.scatter_(-1, top2, p2)
        if self.has_gate:
            gl = _fp32_eval(self.gate, h32).squeeze(-1)
            g = 0.05 + 0.90 * torch.sigmoid(gl)
        else:
            g = torch.full((B, T), 0.5, dtype=torch.float32, device=h32.device)
        mode = ctx.get("intervention") if ctx else None
        if mode == "B":
            g = torch.full_like(g, 0.5)
        elif mode == "D":
            g = _cyclic_shift_gate(g, mask)
        return weights, g, top2

    def forward(self, z: torch.Tensor):
        ctx = get_ctx() or {}
        base_out = self.base(z)
        shared = F.linear(F.linear(z, self.shared_A.to(z.dtype)),
                          self.shared_B.to(z.dtype)) * self.shared_scale
        out = base_out + shared
        if self.variant == "V1":
            return out
        h = self.holder.get("h")
        if h is None:
            raise RuntimeError("ExpertFC2.forward called before its fc1: holder missing")
        if h.shape[0] != z.shape[0] or h.shape[1] != z.shape[1]:
            raise RuntimeError(f"holder h {tuple(h.shape)} vs z {tuple(z.shape)} mismatch")
        mask = ctx.get("valid_mask")
        if mask is not None:
            mask = mask.to(device=z.device, dtype=torch.bool)
        h32 = h.float()
        weights, g, top2 = self._weights(h32, mask, ctx)
        # vectorised experts: U = z A^T (K,B,T,r); residual = sum_k w_k (U_k B_k^T)
        A = self.expert_A.to(z.dtype)
        Bm = self.expert_B.to(z.dtype)
        U = torch.einsum("bti,kri->kbtr", z, A)
        WU = U * weights.permute(2, 0, 1).to(z.dtype).unsqueeze(-1)
        resid = torch.einsum("kbtr,kor->bto", WU, Bm) * self.expert_scale
        g_eff = g.unsqueeze(-1).to(z.dtype)
        if mask is not None:
            m = mask.unsqueeze(-1).to(z.dtype)
            resid = resid * m * g_eff
        else:
            resid = resid * g_eff
        mode = ctx.get("intervention")
        if mode == "C":
            resid = torch.zeros_like(resid)
        out = out + resid
        self._record(ctx, weights, g, top2, mask, resid, U, Bm)
        return out

    # -- routing / gate statistics (FP32, valid frames only) ----------------
    def _record(self, ctx, weights, g, top2, mask, resid, U, Bm):
        stats = ctx.get("stats")
        routes = ctx.get("routes")
        if stats is None and routes is None:
            return
        # routes: dynamic-bias counts, valid frames only (M2/M3 only used later)
        if routes is not None:
            r = routes.setdefault(self._layer_key, {"C": torch.zeros(self.K, dtype=torch.float64),
                                                    "N": 0})
            if top2 is not None:
                sel = top2[mask] if mask is not None else top2.reshape(-1, TOP_K)
                sel_cpu = sel.detach().to("cpu").to(torch.int64)
                counts = torch.zeros(self.K, dtype=torch.float64)
                for j in range(TOP_K):
                    counts += torch.bincount(sel_cpu[:, j], minlength=self.K).to(torch.float64)
                r["C"] += counts
                r["N"] += int(sel_cpu.shape[0])
        if stats is None:
            return
        st = stats.setdefault(self._layer_key or "layer", {})
        st.setdefault("n_frames", 0)
        if mask is not None:
            flat_m = mask.reshape(-1)
            n_valid = int(flat_m.sum().item())
        else:
            flat_m = torch.ones(weights.shape[0] * weights.shape[1], dtype=torch.bool,
                                device=weights.device)
            n_valid = int(flat_m.numel())
        st["n_frames"] += n_valid
        flat_cpu = flat_m.to("cpu")
        if top2 is not None:
            sel = top2.detach().reshape(-1, TOP_K).to("cpu")[flat_cpu]
            for j in range(TOP_K):
                cnt = torch.bincount(sel[:, j], minlength=self.K).tolist()
                key = f"slot{j}_counts"
                cur = st.setdefault(key, [0] * self.K)
                for k in range(self.K):
                    cur[k] += int(cnt[k])
            pair = sel.sort(dim=-1).values
            combos = st.setdefault("combo_counts", {k: 0 for k in COMBO_KEYS})
            for i, j in zip(pair[:, 0].tolist(), pair[:, 1].tolist()):
                key = f"{i},{j}"
                if key in combos:
                    combos[key] += 1
        gv = (g.detach().reshape(-1)[flat_m] if mask is not None else g.detach().reshape(-1)).to(torch.float32).cpu()
        st.setdefault("gate_values", []).append(gv)
        rn = torch.linalg.vector_norm(resid.detach().reshape(-1, self.out_features).float(), dim=-1)
        rnv = (rn[flat_m] if mask is not None else rn).to(torch.float32).cpu()
        st["resid_norm_sum"] = st.get("resid_norm_sum", 0.0) + float(rnv.sum().item())
        st["resid_norm_sq_sum"] = st.get("resid_norm_sq_sum", 0.0) + float((rnv * rnv).sum().item())
        st["resid_norm_count"] = st.get("resid_norm_count", 0) + int(rnv.numel())
        st["resid_norm_max"] = max(st.get("resid_norm_max", 0.0), float(rnv.max().item()) if rnv.numel() else 0.0)
        # pairwise cosine similarity of expert outputs (valid frames only)
        E = torch.einsum("kbtr,kor->kbto", U, Bm).float()
        if mask is not None:
            Ev = E.reshape(self.K, -1, self.out_features)[:, flat_m, :]
        else:
            Ev = E.reshape(self.K, -1, self.out_features)
        cos = st.setdefault("cos_sum", {k: 0.0 for k in COMBO_KEYS})
        cosn = st.setdefault("cos_counts", {k: 0 for k in COMBO_KEYS})
        nv = Ev.shape[1]
        if nv > 0:
            En = F.normalize(Ev, dim=-1, eps=1e-12)
            for i in range(self.K):
                for j in range(i + 1, self.K):
                    key = f"{i},{j}"
                    cos[key] = cos.get(key, 0.0) + float((En[i] * En[j]).sum().item())
                    cosn[key] = cosn.get(key, 0) + nv
        st["dynamic_bias"] = [round(float(x), 8) for x in self.dynamic_bias.float().cpu()]
        st["variant"] = self.variant


def _cyclic_shift_gate(g: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Intervention D: cyclically shift each sentence's valid-frame gate by half length."""
    out = torch.zeros_like(g)
    if mask is None:
        L = g.shape[1]
        half = L // 2
        out[:] = torch.roll(g, half, dims=1)
        return out
    for b in range(g.shape[0]):
        L = int(mask[b].sum().item())
        if L <= 0:
            continue
        seq = g[b, :L]
        half = L // 2
        out[b, :L] = torch.roll(seq, half, dims=0)
    return out


def summarize_stats(stats: dict) -> dict:
    """Convert raw accumulated stats to the report form."""
    out = {}
    for key, st in sorted((stats or {}).items()):
        n = int(st.get("n_frames", 0))
        d = {"n_valid_frames": n, "variant": st.get("variant")}
        if st.get("slot0_counts") is not None:
            s0 = st.get("slot0_counts", [0] * N_EXPERTS)
            s1 = st.get("slot1_counts", [0] * N_EXPERTS)
            tot = max(1, sum(s0) + sum(s1))
            d["top2_selection_rate"] = [round((s0[k] + s1[k]) / tot, 6) for k in range(N_EXPERTS)]
            d["slot0_share"] = [round(s0[k] / max(1, sum(s0)), 6) for k in range(N_EXPERTS)]
            d["slot1_share"] = [round(s1[k] / max(1, sum(s1)), 6) for k in range(N_EXPERTS)]
            combos = st.get("combo_counts", {})
            ct = max(1, sum(combos.values()))
            d["combo_distribution"] = {k: round(v / ct, 6) for k, v in sorted(combos.items())}
        if st.get("gate_values"):
            gv = torch.cat([x.reshape(-1).float() for x in st["gate_values"]])
            if gv.numel() > 0:
                d["gate_mean"] = round(float(gv.mean()), 6)
                d["gate_std"] = round(float(gv.std(unbiased=False)), 6)
                q = torch.quantile(gv, torch.tensor([0.05, 0.5, 0.95]))
                d["gate_p05"], d["gate_median"], d["gate_p95"] = [round(float(x), 6) for x in q]
        if st.get("resid_norm_count"):
            c = int(st["resid_norm_count"])
            mean = float(st.get("resid_norm_sum", 0.0)) / c
            sq = float(st.get("resid_norm_sq_sum", 0.0)) / c
            d["expert_residual_norm"] = {
                "mean": round(mean, 6), "std": round(max(0.0, sq - mean * mean) ** 0.5, 6),
                "max": round(float(st.get("resid_norm_max", 0.0)), 6)}
        if st.get("cos_sum"):
            cs = st.get("cos_sum", {})
            cn = st.get("cos_counts", {})
            d["expert_output_cosine"] = {k: round(cs[k] / max(1, cn.get(k, 1)), 6) for k in sorted(cs)}
        if st.get("dynamic_bias") is not None:
            d["dynamic_bias"] = st["dynamic_bias"]
        out[key] = d
    return out


# ---------------------------------------------------------------------------
# injection
# ---------------------------------------------------------------------------
def _set_module(model, dotted: str, new: nn.Module):
    parts = dotted.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def _deep_layers(model, deep_layers):
    enc = model.model.encoder if hasattr(model, "model") and hasattr(model.model, "encoder") else model.encoder
    n = len(enc.layers)
    if deep_layers is None:
        start = max(0, n - 4)
        return tuple(range(start, n))
    return tuple(int(i) for i in deep_layers)


def inject_v2(model, variant: str, seed: int = 42, generator: Optional[torch.Generator] = None,
              deep_layers=None, gamma: float = 1e-3) -> dict:
    """Attach v2.0 LoRA/expert/router/gate modules in place and freeze the base."""
    if variant not in VARIANTS_V2:
        raise ValueError(f"unknown v2 variant {variant!r}")
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed) * 7919 + 13)
    for p in model.parameters():
        p.requires_grad_(False)
    base = model.model if hasattr(model, "model") else model
    enc = base.encoder
    dec = base.decoder
    deep = set(_deep_layers(model, deep_layers))
    fc2_map = {}
    # encoder layers (attn first, then FFN) — fixed order for deterministic init
    for i, layer in enumerate(enc.layers):
        for name in ATTN_TARGETS:
            mod = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(mod, 8, 16, generator))
        if i in deep:
            old_fc1 = layer.fc1
            old_fc2 = layer.fc2
            fc1 = FC1WithHolder(old_fc1, 4, 8, generator)
            fc2 = ExpertFC2(old_fc2, variant, generator, hidden_dim=old_fc1.in_features,
                            gamma=gamma)
            fc2.holder = fc1.holder
            fc2._layer_key = f"encoder.L{i}"
            layer.fc1 = fc1
            layer.fc2 = fc2
            fc2_map[f"encoder.L{i}"] = fc2
        else:
            layer.fc1 = LoRALinear(layer.fc1, 8, 16, generator)
            layer.fc2 = LoRALinear(layer.fc2, 8, 16, generator)
    # decoder layers
    for i, layer in enumerate(dec.layers):
        for attn_name in ("self_attn", "encoder_attn"):
            attn = getattr(layer, attn_name)
            for name in ATTN_TARGETS:
                mod = getattr(attn, name)
                setattr(attn, name, LoRALinear(mod, 8, 16, generator))
        layer.fc1 = LoRALinear(layer.fc1, 8, 16, generator)
        layer.fc2 = LoRALinear(layer.fc2, 8, 16, generator)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    handle = {"variant": variant, "encoder_fc2": fc2_map,
              "deep_layers": tuple(sorted(deep)), "seed": int(seed),
              "trainable_params": int(trainable)}
    model._v2_handle = handle
    return handle


def v2_state_keys(model) -> list:
    keys = [n for n, p in model.named_parameters() if p.requires_grad]
    keys += [n for n, b in model.named_buffers() if n.endswith("dynamic_bias")]
    return keys


def v2_state_dict(model) -> dict:
    sd = model.state_dict()
    return {k: sd[k].detach().cpu().clone() for k in v2_state_keys(model)}


def v2_load_state_dict(model, state: dict) -> list:
    missing = [k for k in state if k not in model.state_dict()]
    if missing:
        raise KeyError(f"unknown v2 state keys: {missing[:3]}")
    res = model.load_state_dict({k: v for k, v in state.items()}, strict=False)
    return list(res.missing_keys)


def assert_expected_params(model, variant: str) -> int:
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if variant in EXPECTED_TRAINABLE:
        cfg = getattr(model, "config", None)
        is_small = (cfg is not None and getattr(cfg, "d_model", None) == 768
                    and getattr(cfg, "encoder_layers", None) == 12
                    and getattr(cfg, "decoder_layers", None) == 12
                    and getattr(cfg, "encoder_ffn_dim", None) == 3072
                    and getattr(cfg, "decoder_ffn_dim", None) == 3072)
        if is_small and n != EXPECTED_TRAINABLE[variant]:
            raise AssertionError(
                f"{variant}: trainable params {n} != expected {EXPECTED_TRAINABLE[variant]}")
    return int(n)


def param_breakdown(model) -> dict:
    out = {"attn": 0, "decoder_ffn": 0, "encoder_ffn_shallow": 0,
           "encoder_ffn_deep_fc1": 0, "encoder_ffn_deep_fc2_shared": 0,
           "experts": 0, "router": 0, "gate": 0, "other": 0}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        c = int(p.numel())
        if "self_attn" in n or "encoder_attn" in n:
            out["attn"] += c
        elif "decoder.layers" in n and (".fc1" in n or ".fc2" in n):
            out["decoder_ffn"] += c
        elif "encoder.layers" in n and ".fc1" in n:
            idx = int(n.split("encoder.layers.")[1].split(".")[0])
            out["encoder_ffn_deep_fc1" if idx >= 8 else "encoder_ffn_shallow"] += c
        elif "encoder.layers" in n and ".fc2" in n:
            if "expert_" in n:
                out["experts"] += c
            elif "shared_" in n:
                idx = int(n.split("encoder.layers.")[1].split(".")[0])
                out["encoder_ffn_deep_fc2_shared" if idx >= 8 else "encoder_ffn_shallow"] += c
            else:
                out["other"] += c
        elif ".router." in n:
            out["router"] += c
        elif ".gate." in n:
            out["gate"] += c
        else:
            out["other"] += c
    return out


def apply_dynamic_bias(model, routes: dict) -> dict:
    """Update dynamic_bias after a *successful* optimizer step (M2/M3 only).

    routes[layer_key] = {"C": (4,) float64 counts, "N": int valid frames}
    q_k = C_k / (2N) ; d_k = sign(0.25 - q_k) ; b += gamma * (d - mean(d))
    Asserts sum(C_k) == 2N for every layer with N > 0.
    """
    handle = getattr(model, "_v2_handle", None)
    if handle is None:
        return {}
    variant = handle["variant"]
    if variant not in ("M2", "M3"):
        return {}
    traj = {}
    for lk, fc2 in handle["encoder_fc2"].items():
        r = routes.get(lk)
        if r is None or r["N"] <= 0:
            continue
        C = r["C"].to(torch.float64)
        N = int(r["N"])
        s = int(round(float(C.sum().item())))
        if s != 2 * N:
            raise AssertionError(f"{lk}: sum(C_k)={s} != 2N={2 * N}")
        q = C / float(2 * N)
        d = torch.sign(0.25 - q)
        d = d - d.mean()
        d = d.to(device=fc2.dynamic_bias.device)
        with torch.no_grad():
            fc2.dynamic_bias.copy_((fc2.dynamic_bias.to(torch.float64) + fc2.gamma * d).to(torch.float32))
        traj[lk] = [round(float(x), 8) for x in fc2.dynamic_bias.float().cpu()]
    return traj


def current_bias(model) -> dict:
    handle = getattr(model, "_v2_handle", None)
    if handle is None:
        return {}
    return {lk: [round(float(x), 8) for x in fc2.dynamic_bias.float().cpu()]
            for lk, fc2 in handle["encoder_fc2"].items()}
