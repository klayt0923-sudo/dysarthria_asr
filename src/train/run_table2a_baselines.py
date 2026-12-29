#!/usr/bin/env python3
"""EXP003 Table 2A — independent baseline runner (Whisper / SSL+CTC, Kaggle T4 fp16).

New independent code for Table 2A only; it does NOT modify any EXP003 D1 entry or
frozen model file.  It consumes the exact same fold_05/fold_08 whitelist bundle
(11,695 train / 2,040 val; test=0, Block-2=0) and the same text normalization /
WER / CER scoring functions as EXP003.  Outputs only de-identified aggregate
metrics in an atomic per-unit JSON (hardware=Kaggle-T4, precision=fp16).

Supported:
  --family whisper --mode zs|lora|ft  (LoRA = V1 structure: all Enc+Dec attn
      q/k/v/o + FFN fc1/fc2, r=8 alpha=16 dropout=0, lr=1e-4 wd=0.01)
  --family ctc     --mode zs|ft       (pretrained wav2vec2/hubert CTC models:
      freeze CNN feature_extractor, fine-tune Transformer backbone + CTC head,
      dynamic batch padding, greedy CTC decode, no external LM / no lexicon)

Whisper EOS bias sweep delta=0,3,5 via a LogitsProcessor that only adds delta to
eos_token_id at each decode step; evaluation is FP32, generate(64), pure val_ce
best selection, deterministic per-epoch shuffle.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import package_dataset_v2 as PKG  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402

SEED = 42
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
LORA_R = 8
LORA_ALPHA = 16.0
EOS_DELTAS_DEFAULT = (0.0, 3.0, 5.0)
MAX_NEW_TOKENS = 64

# Exact 32-token English character vocab layout of the standard wav2vec2/HuBERT
# LibriSpeech CTC tokenizer (uppercase + apostrophe + word delimiter "|").
CTC_CHAR_VOCAB = {
    "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4,
    "E": 5, "T": 6, "A": 7, "O": 8, "N": 9, "I": 10, "H": 11,
    "S": 12, "R": 13, "D": 14, "L": 15, "U": 16, "M": 17,
    "W": 18, "C": 19, "F": 20, "G": 21, "Y": 22, "P": 23,
    "B": 24, "V": 25, "K": 26, "'": 27, "X": 28, "J": 29,
    "Q": 30, "Z": 31,
}


class SimpleCTCTokenizer:
    """Minimal tokenizer-like object for SSL backbones without a CTC tokenizer."""

    def __init__(self):
        self.vocab = dict(CTC_CHAR_VOCAB)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3

    def get_vocab(self):
        return dict(self.vocab)


# ---------------------------------------------------------------------------
# de-identified error accounting (same definitions as EXP003 diagnostics)
# ---------------------------------------------------------------------------
def align_counts(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0, 0, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            v = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            d = prev[j] + 1
            ins = row[j - 1] + 1
            row[j] = v if (v <= d and v <= ins) else (d if d <= ins else ins)
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
                0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, D, I


def char_edits(a, b):
    a = a.replace(" ", "")
    b = b.replace(" ", "")
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]


def has_repeat3(words):
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    return False


def score_rows(hyps, items):
    if len(hyps) != len(items) or set(hyps) != {x["utt_id"] for x in items}:
        raise ValueError("missing or duplicate prediction IDs")
    rows = []
    for it in items:
        ref_n = M.dsr_normalize(it["word"])
        hyp_n = M.dsr_normalize(hyps[it["utt_id"]])
        ref, hyp = ref_n.split(), hyp_n.split()
        S, D, I = align_counts(ref, hyp)
        rows.append({
            "spk": it["speaker"], "cohort": it["cohort"], "severity": it["severity"],
            "ref_words": len(ref), "hyp_words": len(hyp),
            "ref_chars": len(ref_n.replace(" ", "")),
            "char_edits": char_edits(ref_n, hyp_n),
            "S": S, "D": D, "I": I, "word_edits": S + D + I,
            "exact": (S + D + I) == 0, "ins_any": I >= 1, "multi_ins": I >= 2,
            "empty": len(hyp) == 0, "repeat3": has_repeat3(hyp),
        })
    return rows


def _basic(rows):
    n = len(rows)
    if not n:
        return {"n_utterances": 0}
    rw = sum(r["ref_words"] for r in rows)
    rc = sum(r["ref_chars"] for r in rows)
    S = sum(r["S"] for r in rows)
    D = sum(r["D"] for r in rows)
    I = sum(r["I"] for r in rows)
    ce = sum(r["char_edits"] for r in rows)
    by_spk = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        b = by_spk[r["spk"]]
        b[0] += r["word_edits"]
        b[1] += r["ref_words"]
        b[2] += r["char_edits"]
        b[3] += r["ref_chars"]
    wer = {k: v[0] / max(1, v[1]) for k, v in by_spk.items()}
    cer = {k: v[2] / max(1, v[3]) for k, v in by_spk.items()}
    return {
        "n_utterances": n, "n_speakers": len(by_spk), "ref_words": rw,
        "ref_chars": rc, "S": S, "D": D, "I": I,
        "S_pp": round(100.0 * S / max(1, rw), 4),
        "D_pp": round(100.0 * D / max(1, rw), 4),
        "I_pp": round(100.0 * I / max(1, rw), 4),
        "wer_pooled": round((S + D + I) / max(1, rw), 6),
        "cer_pooled": round(ce / max(1, rc), 6),
        "macro_speaker_wer": round(sum(wer.values()) / len(wer), 6) if wer else None,
        "macro_speaker_cer": round(sum(cer.values()) / len(cer), 6) if cer else None,
        "exact_acc": round(sum(1 for r in rows if r["exact"]) / n, 6),
        "empty_rate": round(sum(1 for r in rows if r["empty"]) / n, 6),
        "ins_any_rate": round(sum(1 for r in rows if r["ins_any"]) / n, 6),
        "multi_ins_rate": round(sum(1 for r in rows if r["multi_ins"]) / n, 6),
        "repeat_loop_rate": round(sum(1 for r in rows if r["repeat3"]) / n, 6),
    }


def summarize_hyps(hyps, items):
    rows = score_rows(hyps, items)
    out = {"patient": _basic([r for r in rows if r["cohort"] == "dysarthric"]),
           "control": _basic([r for r in rows if r["cohort"] == "control"])}
    for c in ("patient", "control"):
        a = out[c]
        out[c + "_macro_wer"] = a.get("macro_speaker_wer")
        out[c + "_macro_cer"] = a.get("macro_speaker_cer")
    return out


# ---------------------------------------------------------------------------
# data / audio helpers
# ---------------------------------------------------------------------------
def load_whitelist(args):
    manifest = PKG.load_manifest(args.manifest)
    fold_roles, _ = PKG.load_fold_roles(args.fold_csv)
    reserved = PKG.load_reserved(args.reserved)
    bundles = json.loads(Path(args.bundle_sha_json).read_text(encoding="utf-8"))
    info = bundles["folds"][args.fold]
    bundle = PKG.verify_bundle_file(info["file"], info["sha256"], fold_roles, manifest,
                                    reserved, expected=PKG.EXPECTED_COUNTS[args.fold])
    if bundle["fold"] != args.fold:
        raise PKG.PackError("valid bundle belongs to a different fold")
    args.bundle_sha256 = info["sha256"]
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index

    roots = [str(x) for x in args.audio_root]
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    audio_index = build_audio_index(roots, anon)
    items = {"train": [], "val": []}
    for row in bundle["rows"]:
        uid = row["utt_id"]
        role = row["role"]
        if role not in ("train", "val"):
            continue
        rec = manifest[uid]
        p = audio_index.get((row["spk_anon"], rec["block"], rec["prompt_id"]))
        if p is None:
            raise FileNotFoundError(f"audio index miss for utt {uid}")
        items[role].append({
            "utt_id": uid, "speaker": row["spk_anon"],
            "cohort": row.get("cohort", rec.get("cohort", "")),
            "severity": row.get("severity_band", rec.get("severity_band", "")),
            "word": rec.get("word") or "", "prompt_kind": rec.get("prompt_kind", ""),
            "audio_path": str(p),
        })
    if len(items["val"]) != PKG.EXPECTED_COUNTS[args.fold]["val"]:
        raise RuntimeError("val count mismatch")
    if len(items["train"]) != PKG.EXPECTED_COUNTS[args.fold]["train"]:
        raise RuntimeError("train count mismatch")
    return items


def load_wav_16k(path):
    try:
        import soundfile as sf
        wav, sr = sf.read(str(path), dtype="float32")
    except Exception:
        import wave
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            raise RuntimeError("wave fallback expects 16-bit PCM")
        wav = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        if ch > 1:
            wav = wav.reshape(-1, ch).mean(axis=1)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        try:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype("float32")
        except Exception:
            old_n = len(wav)
            new_n = int(round(old_n * 16000.0 / float(sr)))
            wav = np.interp(np.linspace(0, old_n - 1, new_n),
                            np.arange(old_n), wav).astype("float32")
    return torch.from_numpy(np.asarray(wav, dtype="float32"))


def epoch_order(ids, seed, epoch):
    out = list(ids)
    random.Random(int(seed) * 1000003 + int(epoch) * 7919 + 17).shuffle(out)
    return out


def batch_ids_for_step(order, step_idx, steps_per_epoch, eff_batch):
    epoch = (step_idx - 1) // steps_per_epoch
    offset = (step_idx - 1) % steps_per_epoch
    start = offset * int(eff_batch)
    return list(order[start:start + int(eff_batch)])


def lr_scale(step, total_steps, warmup_fraction=0.10):
    warm = max(1, int(round(total_steps * warmup_fraction)))
    if step < warm:
        return float(step + 1) / float(warm)
    progress = float(step - warm) / float(max(1, total_steps - warm))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def _unique_trainable(model):
    seen, out = set(), []
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def unit_best_path(out_dir, family, model_id, fold, mode):
    """Per-unit best state path: concurrent folds/modes must never share best.pt."""
    slug = str(model_id).replace("/", "__").replace(" ", "_")
    return Path(out_dir) / f".best_{family}_{slug}_{fold}_{mode}.pt"


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return self.base(x) + delta


def inject_whisper_lora(model, r=LORA_R, alpha=LORA_ALPHA):
    for p in model.parameters():
        p.requires_grad_(False)
    targets = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in LORA_TARGETS:
            targets.append(name)
    for name in targets:
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        old = getattr(parent, attr)
        setattr(parent, attr, LoRALinear(old, r=r, alpha=alpha, dropout=0.0))


class EOSBiasProcessor:
    """Minimal LogitsProcessor-like callable (works without importing transformers)."""

    def __init__(self, eos_token_id, delta):
        self.eos = int(eos_token_id)
        self.delta = float(delta)

    def __call__(self, input_ids, scores):
        if self.delta == 0.0:
            return scores
        out = scores.clone()
        out[..., self.eos] = out[..., self.eos] + self.delta
        return out


def _whisper_labels(items, tok, eot):
    out = []
    for it in items:
        ids = tok(M.dsr_normalize(it["word"]), add_special_tokens=False).input_ids
        out.append(list(ids) + [int(eot)])
    return out


def _pad_labels(labels, pad_value=-100):
    m = max(len(x) for x in labels)
    out = torch.full((len(labels), m), pad_value, dtype=torch.long)
    for i, x in enumerate(labels):
        out[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return out


def _whisper_eval_ce(model, val_feats, val_labels, device, max_batch=8):
    model.eval()
    losses = []
    n = 0
    try:
        with torch.no_grad():
            for i in range(0, len(val_feats), max_batch):
                feats = val_feats[i:i + max_batch].to(device)
                labels = _pad_labels(val_labels[i:i + max_batch]).to(device)
                loss = model(input_features=feats, labels=labels).loss
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("non-finite Whisper val loss")
                bs = int(labels.ne(-100).sum())
                losses.append(float(loss.detach().cpu()) * bs)
                n += bs
    finally:
        model.train()
    return sum(losses) / max(1, n)


def _whisper_generate(model, val_feats, tok, device, eos_id, delta, batch=8):
    model.eval()
    hyps = {}
    try:
        with torch.no_grad():
            for i in range(0, len(val_feats), batch):
                feats = val_feats[i:i + batch].to(device)
                kw = {"max_new_tokens": MAX_NEW_TOKENS, "num_beams": 1, "do_sample": False}
                if float(delta) != 0.0:
                    try:
                        from transformers import LogitsProcessorList
                        kw["logits_processor"] = LogitsProcessorList(
                            [EOSBiasProcessor(eos_id, delta)])
                    except Exception:
                        kw["logits_processor"] = [EOSBiasProcessor(eos_id, delta)]
                seq = model.generate(feats, **kw)
                texts = tok.batch_decode(seq, skip_special_tokens=True)
                for j, t in enumerate(texts):
                    hyps[i + j] = str(t).strip()
        return [hyps[i] for i in range(len(val_feats))]
    finally:
        model.train()


def _update(model, opt, params, scaler, ids, micro, loss_fn, *, ctc_stats=None):
    """One successful update. Retry gradient overflows on the same effective batch."""
    model.train()
    groups = [ids[i:i+micro] for i in range(0, len(ids), micro)]
    for attempt in range(8):
        opt.zero_grad(set_to_none=True)
        for group in groups:
            # CTC mean averages utterances. The final groups can be 4,4,4,3.
            try:
                raw = loss_fn(group)
                loss = (raw * (len(group) / len(ids)) if ctc_stats is not None
                        else raw / len(groups))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite forward loss, no optimizer update")
            except FloatingPointError:
                if ctc_stats is not None:
                    ctc_stats["nonfinite_forward"] += 1
                opt.zero_grad(set_to_none=True)
                raise
            (scaler.scale(loss) if scaler is not None else loss).backward()
        if scaler is None:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            return attempt
        scaler.unscale_(opt)
        old = scaler.get_scale()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not bool(torch.isfinite(norm)):
            # Skip the entire optimizer update and clear unscale_ state.
            if ctc_stats is not None:
                ctc_stats["overflow_retries"] += 1
            scaler.update(new_scale=old * 0.25)
            continue
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old:
            return attempt
        if ctc_stats is not None:
            ctc_stats["overflow_retries"] += 1
    raise FloatingPointError("8 failed attempts on the same effective batch")


def run_whisper(args, items, device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    t0 = time.time()
    best_path = unit_best_path(args.out_dir, "whisper", args.model_id, args.fold, args.mode)
    model_src = args.model_dir or args.model_id
    processor = WhisperProcessor.from_pretrained(model_src, local_files_only=bool(args.model_dir))
    tok = processor.tokenizer
    fe = processor.feature_extractor
    model = WhisperForConditionalGeneration.from_pretrained(
        model_src, local_files_only=bool(args.model_dir), dtype=torch.float32)
    if args.mode != "zs" and (args.grad_checkpointing or model.config.d_model >= 1024):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    def features_for(item):
        wav = load_wav_16k(item["audio_path"])
        return fe(wav.numpy(), sampling_rate=16000, return_tensors="pt").input_features[0]

    val_feats = torch.stack([features_for(it) for it in items["val"]])
    eot = getattr(tok, "eot_token_id", None) or tok.eos_token_id
    val_labels = _whisper_labels(items["val"], tok, eot)
    train_labels = _whisper_labels(items["train"], tok, eot)
    train_by_id = {it["utt_id"]: (it, lab) for it, lab in zip(items["train"], train_labels)}

    mode = args.mode
    if mode == "lora":
        inject_whisper_lora(model)
    elif mode == "ft":
        for p in model.parameters():
            p.requires_grad_(True)
    elif mode != "zs":
        raise ValueError(f"unsupported whisper mode {mode!r}")
    if mode == "zs":
        model.requires_grad_(False)
    model.to(device)
    total_params, trainable_params = param_counts(model)
    trainable = _unique_trainable(model)
    overflow_retries = 0
    relay = (args.hardware == "r10-L40S-fp16" and mode == "lora"
             and args.model_id == "openai/whisper-medium.en")
    if relay and (total_params, trainable_params) != (772507648, 8650752):
        raise RuntimeError("wrong medium.en base or LoRA injection")
    if mode == "lora":
        lr, wd = 1e-4, 0.01
    elif mode == "ft":
        lr, wd = 1e-5, 0.01
    else:
        lr, wd = 0.0, 0.0

    if args.precision == "fp16":
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda") if device.startswith("cuda") else None
    else:
        amp_dtype = None
        scaler = None

    best_val = None
    best_step = 0
    final_step = 0
    if mode != "zs":
        train_ids = [it["utt_id"] for it in items["train"]]
        steps_per_epoch = int(math.ceil(len(train_ids) / 16.0))
        total_steps = steps_per_epoch * args.max_epochs
        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_scale(s, total_steps, 0.10))
        micro, accum = args.micro_batch, args.grad_accum
        if micro <= 0 or accum <= 0:
            micro = 2 if total_params > 500_000_000 else 4
            accum = max(1, 16 // micro)
        if micro * accum != 16:
            raise ValueError("micro_batch * grad_accum must equal 16")
        steps_per_eval = max(1, steps_per_epoch // 2)
        patience = 0
        step = 0
        for epoch in range(args.max_epochs):
            if args.max_session_seconds and time.time() - t0 > args.max_session_seconds:
                raise TimeoutError("whisper session budget exceeded")
            order = epoch_order(train_ids, SEED, epoch)
            for s in range(steps_per_epoch):
                step += 1
                ids = order[s * 16:(s + 1) * 16]
                if not ids:
                    step -= 1
                    break
                def loss_fn(sub):
                    feats = torch.stack([features_for(train_by_id[u][0]) for u in sub]).to(device)
                    labels = _pad_labels([train_by_id[u][1] for u in sub]).to(device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=scaler is not None):
                        return model(input_features=feats, labels=labels).loss
                try:
                    overflow_retries += _update(model, opt, trainable, scaler, ids, micro, loss_fn)
                except FloatingPointError:
                    if relay:
                        raise  # Never count a failed effective batch as a successful step.
                    overflow_retries += 1
                    opt.zero_grad(set_to_none=True)
                    model.train()
                    continue
                sched.step()
                final_step = step
                if step % steps_per_eval == 0 or step == total_steps:
                    vl = _whisper_eval_ce(model, val_feats, val_labels, device)
                    if best_val is None or vl < best_val - 1e-9:
                        best_val = vl
                        best_step = step
                        patience = 0
                        tmp = best_path.with_suffix(f".{os.getpid()}.tmp")
                        torch.save(model.state_dict(), tmp)
                        os.replace(tmp, best_path)
                    else:
                        patience += 1
                        if patience >= args.patience:
                            break
            if patience >= args.patience:
                break
        if best_step <= 0 or not best_path.is_file():
            raise RuntimeError("no verified best checkpoint for this run")
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        restored = _whisper_eval_ce(model, val_feats, val_labels, device)
        if relay and not math.isclose(best_val, restored, rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError("restored best Whisper CE differs from selection")
        best_val = restored
    else:
        best_val = _whisper_eval_ce(model, val_feats, val_labels, device)

    peak_mb = 0.0
    if device.startswith("cuda"):
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    eos_id = getattr(tok, "eos_token_id", None) or getattr(model.config, "eos_token_id", 50257)
    eos_out = {}
    for delta in args.eos_deltas:
        hyps = _whisper_generate(model, val_feats, tok, device, eos_id, delta)
        eos_out[str(float(delta))] = summarize_hyps(
            {it["utt_id"]: h for it, h in zip(items["val"], hyps)}, items["val"])
    report = _base_report(args, "whisper", "greedy_generate64_eos_bias",
                          total_params, trainable_params, best_val, best_step,
                          final_step, peak_mb, time.time() - t0, eos_out)
    report["overflow_retries"] = overflow_retries
    return report


# ---------------------------------------------------------------------------
# SSL + CTC
# ---------------------------------------------------------------------------
def ctc_encode_text(text, vocab, unk_id):
    norm = M.dsr_normalize(text)
    use_upper = ("A" in vocab and "a" not in vocab)
    s = norm.upper() if use_upper else norm
    if "|" in vocab:
        s = s.replace(" ", "|")
    else:
        s = s.replace(" ", "")
    ids = []
    for ch in s:
        tid = vocab.get(ch)
        if tid is None or int(tid) == int(unk_id):
            raise ValueError(f"CTC target char not in tokenizer vocab: {ch!r}")
        ids.append(int(tid))
    if not ids:
        raise ValueError("CTC target is empty after normalization")
    return ids


def ctc_collate(waves):
    max_len = max(int(w.shape[-1]) for w in waves)
    batch = len(waves)
    wav_pad = torch.zeros(batch, max_len, dtype=torch.float32)
    mask = torch.zeros(batch, max_len, dtype=torch.long)
    lengths = torch.zeros(batch, dtype=torch.long)
    for i, w in enumerate(waves):
        n = int(w.shape[-1])
        wav_pad[i, :n] = w
        mask[i, :n] = 1
        lengths[i] = n
    return wav_pad, mask, lengths


def decode_ctc_ids(ids, id_to_token, blank_id=0, pad_id=0):
    out = []
    prev = None
    for i in ids:
        i = int(i)
        if i == prev:
            continue
        prev = i
        if i == blank_id or i == pad_id:
            continue
        tok = id_to_token.get(i, "")
        if tok in ("<s>", "</s>", "<pad>", "<unk>"):
            continue
        out.append(tok)
    text = "".join(out).replace("|", " ")
    return M.dsr_normalize(text)


def _ctc_base(model):
    for attr in ("wav2vec2", "hubert", "wavlm"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return None


def _ctc_out_lengths(model, lengths):
    base = _ctc_base(model)
    if base is not None and hasattr(base, "_get_feat_extract_output_lengths"):
        return base._get_feat_extract_output_lengths(lengths)
    # wav2vec2 conv stack fallback
    out = torch.zeros_like(lengths)
    for i, L in enumerate(lengths.tolist()):
        x = int(L)
        for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
            x = (x - k) // s + 1
        out[i] = max(0, x)
    return out


def _ctc_frontend(model_id, src, local):
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor
    arch, norm, mask = {
        "facebook/wav2vec2-base-960h": ("wav2vec2", True, False),
        "facebook/hubert-base-ls960": ("hubert", True, False),
        "microsoft/wavlm-base-plus": ("wavlm", False, True),
    }[model_id]
    fe = Wav2Vec2FeatureExtractor.from_pretrained(src, local_files_only=local)
    if (fe.sampling_rate, fe.do_normalize, fe.return_attention_mask) != (16000, norm, mask):
        raise ValueError("unexpected preprocessor for " + model_id)
    new_head = arch != "wav2vec2"
    tok = (SimpleCTCTokenizer() if new_head else
           Wav2Vec2CTCTokenizer.from_pretrained(src, local_files_only=local))
    if (tok.get_vocab() != CTC_CHAR_VOCAB or tok.pad_token_id != 0 or tok.unk_token_id != 3
            or (not new_head and tok.word_delimiter_token != "|")):
        raise ValueError("unexpected 32-character mapping or CTC blank")
    return arch, tok, new_head, fe


def _native_wave(path, fe):
    x = load_wav_16k(path)
    y = fe(x.numpy(), sampling_rate=16000, padding=False, return_tensors="pt").input_values[0]
    if y.numel() != x.numel() or not torch.isfinite(y).all():
        raise ValueError("bad CTC input")
    return y


def reinit_ctc_head(model, vocab_size):
    """Create/reinitialize a character CTC head (new-head HuBERT/WavLM recipe)."""
    head = getattr(model, "lm_head", None)
    if head is None or int(head.out_features) != int(vocab_size):
        in_features = int(head.in_features) if head is not None else int(model.config.hidden_size)
        model.lm_head = nn.Linear(in_features, int(vocab_size))
    nn.init.normal_(model.lm_head.weight, mean=0.0, std=0.02)
    if getattr(model.lm_head, "bias", None) is not None:
        nn.init.zeros_(model.lm_head.bias)


def build_ctc_optimizer(model, new_head, backbone_lr=3e-5, head_lr=1e-4,
                        weight_decay=0.01, betas=(0.9, 0.999)):
    """Backbone and new CTC head get separate lr groups; reused head uses one group."""
    if not new_head:
        return torch.optim.AdamW(_unique_trainable(model), lr=float(backbone_lr),
                                 betas=tuple(betas), weight_decay=float(weight_decay))
    head_mod = getattr(model, "lm_head", None)
    head_ids = {id(p) for p in head_mod.parameters() if p.requires_grad} if head_mod is not None else set()
    if not head_ids:
        raise RuntimeError("new_head requested but lm_head has no trainable parameters")
    head, backbone, seen = [], [], set()
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if n == "lm_head.weight" or n == "lm_head.bias" or id(p) in head_ids:
            head.append(p)
        else:
            backbone.append(p)
    groups = [
        {"params": backbone, "lr": float(backbone_lr), "weight_decay": float(weight_decay)},
        {"params": head, "lr": float(head_lr), "weight_decay": float(weight_decay)},
    ]
    return torch.optim.AdamW(groups, betas=tuple(betas))


def _ctc_forward(model, wavs, device):
    wav_pad, mask, lengths = ctc_collate(wavs)
    kw = {"attention_mask": mask.to(device)} if model._send_mask else {}
    logits = model(input_values=wav_pad.to(device), **kw).logits
    n = _ctc_out_lengths(model, lengths).long()
    if (logits.ndim != 3 or logits.size(0) != len(wavs) or logits.size(2) != 32
            or n.shape != lengths.shape or n.min() < 1 or n.max() != logits.size(1)):
        raise ValueError("bad CTC logits / lengths")
    return logits, n


def _ctc_loss_batch(model, wavs, targets, device, blank_id=0, *, decoded=None):
    logits, n = _ctc_forward(model, wavs, device)
    if blank_id != 0 or len(wavs) != len(targets):
        raise ValueError("blank / batch mismatch")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("nonfinite CTC logits")
    if decoded is not None:
        decoded.extend(row[:t] for row, t in zip(logits.argmax(-1).tolist(), n.tolist()))
    for y, frames in zip(targets, n.tolist()):
        need = len(y) + sum(i == j for i, j in zip(y, y[1:]))
        if not y or min(y) < 4 or max(y) >= 32 or frames < need:
            raise ValueError(f"invalid target or impossible CTC path: T={frames}, need={need}")
    tgt = torch.tensor([i for y in targets for i in y], dtype=torch.long, device=device)
    tl = torch.tensor([len(y) for y in targets], dtype=torch.long)
    with torch.autocast(logits.device.type, enabled=False):
        lp = logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
        return F.ctc_loss(lp, tgt, n, tl, blank=0, reduction="mean", zero_infinity=True)


def _ctc_eval_loss(model, val_wavs, val_targets, device, max_batch=8, *, decoded=None):
    model.eval()
    total = 0.0
    n = 0
    try:
        with torch.no_grad():
            for i in range(0, len(val_wavs), max_batch):
                wavs = val_wavs[i:i + max_batch]
                tg = val_targets[i:i + max_batch]
                loss = _ctc_loss_batch(model, wavs, tg, device, decoded=decoded)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("non-finite CTC val loss")
                total += float(loss.detach().cpu()) * len(wavs)
                n += len(wavs)
    finally:
        model.train()
    return total / max(1, n)


def _ctc_greedy_decode(model, val_wavs, id_to_token, device, batch=8):
    model.eval()
    texts = []
    try:
        with torch.no_grad():
            for i in range(0, len(val_wavs), batch):
                wavs = val_wavs[i:i + batch]
                logits, n = _ctc_forward(model, wavs, device)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite CTC decode")
                ids = logits.argmax(dim=-1).cpu().tolist()
                for row, frames in zip(ids, n.tolist()):
                    texts.append(decode_ctc_ids(row[:frames], id_to_token))
    finally:
        model.train()
    return texts


def _ctc_update(model, opt, params, scaler, ids, micro, loss_fn, stats):
    """Commit exactly one effective batch. Discard partial gradients on replay."""
    def one(sc):
        _update(model, opt, params, sc, ids, micro,
                lambda sub: loss_fn(sub, sc is not None), ctc_stats=stats)
    replay = False
    try:
        one(scaler)
    except FloatingPointError:
        if scaler is None:
            raise
        # Forward failure is before unscale_. Do not call scaler.update() here.
        # The exhausted gradient-overflow path already reset scaler state.
        replay = True
    if replay:  # release the failed forward graph before recomputing
        stats["fp32_replays"] += 1
        one(None)  # raises on a second failure; never drop a batch
    stats["successful_updates"] += 1
    stats["examples_used"] += len(ids)


def run_ctc(args, items, device):
    from transformers import AutoModelForCTC
    t0 = time.time()
    best_path = unit_best_path(args.out_dir, "ctc", args.model_id, args.fold, args.mode)
    model_src = args.model_dir or args.model_id
    arch, tok, new_head, fe = _ctc_frontend(args.model_id, model_src, bool(args.model_dir))
    model, info = AutoModelForCTC.from_pretrained(
        model_src, local_files_only=bool(args.model_dir), dtype=torch.float32,
        output_loading_info=True, **({"vocab_size": 32, "pad_token_id": 0} if new_head else {}))
    allowed = {"lm_head.weight", "lm_head.bias"} if new_head else set()
    # Pretraining-only feature-mask parameter is absent from CTC checkpoints
    # (wav2vec2-base-960h ships without wav2vec2.masked_spec_embed); it is not
    # used by the CTC forward and is harmlessly newly initialized.
    allowed |= {k for k in info["missing_keys"] if k.endswith("masked_spec_embed")}
    if (model.config.model_type != arch or model.config.pad_token_id != 0 or
            model.lm_head.out_features != 32 or info.get("mismatched_keys") or
            info.get("error_msgs") or set(info["missing_keys"]) - allowed):
        raise ValueError(f"incompatible CTC checkpoint: {info['missing_keys']}")
    model._send_mask = bool(fe.return_attention_mask)
    if new_head:
        reinit_ctc_head(model, len(tok.get_vocab()))
    vocab = tok.get_vocab()
    unk_id = tok.unk_token_id if tok.unk_token_id is not None else 3
    id_to_token = {int(v): k for k, v in vocab.items()}
    blank_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 0

    train_targets = [ctc_encode_text(it["word"], vocab, unk_id) for it in items["train"]]
    val_targets = [ctc_encode_text(it["word"], vocab, unk_id) for it in items["val"]]
    base = _ctc_base(model)
    short = bool(getattr(args, "ctc_short_words", False))
    if short and not (new_head and args.mode == "ft"):
        raise ValueError("--ctc-short-words requires a fresh HuBERT/WavLM head in FT mode")
    if (not new_head) and base is not None and hasattr(base, "masked_spec_embed") and args.mode == "ft":
        # Pretrained CTC checkpoints (wav2vec2-base-960h) omit the pretraining-only
        # masked_spec_embed; HF creates a fresh random vector. With training-mode
        # SpecAugment this unknown vector is injected into masked frames and can
        # destabilize fp16/fp32 logits. Use a neutral zero vector and disable the
        # feature/time masking schedule for reused-head CTC fine-tuning.
        with torch.no_grad():
            base.masked_spec_embed.zero_()
        for cfg in (model.config, getattr(base, "config", model.config)):
            cfg.apply_spec_augment = False
            cfg.mask_time_prob = cfg.mask_feature_prob = 0.0
    if short:
        # Patch after checkpoint load. Keep native input normalization and dropout.
        for cfg in (model.config, base.config):
            cfg.apply_spec_augment = False
            cfg.mask_time_prob = cfg.mask_feature_prob = 0.0
            cfg.layerdrop = 0.0
    if args.grad_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    mode = args.mode
    if mode == "lora":
        raise ValueError("ctc family does not support --mode lora")
    if mode == "zs" and new_head:
        raise ValueError("ctc --mode zs requires a pretrained CTC head/tokenizer")
    if mode == "ft":
        base = _ctc_base(model)
        # all non-feature-extractor params trainable
        for p in model.parameters():
            p.requires_grad_(True)
        if hasattr(model, "freeze_feature_encoder"):
            model.freeze_feature_encoder()
        else:
            base.feature_extractor.requires_grad_(False)
        if short and hasattr(base, "masked_spec_embed"):
            base.masked_spec_embed.requires_grad_(False)
    elif mode == "zs":
        pass
    if mode == "zs":
        model.requires_grad_(False)
    model.to(device)
    total_params, trainable_params = param_counts(model)
    trainable = _unique_trainable(model)
    stats = dict(overflow_retries=0, nonfinite_forward=0, fp32_replays=0,
                 successful_updates=0, examples_used=0)
    history = []
    if args.precision == "fp16":
        amp_dtype = torch.float16
        scaler = (torch.amp.GradScaler("cuda", init_scale=1024)
                  if device.startswith("cuda") else None)
    else:
        amp_dtype = None
        scaler = None

    val_wavs = [_native_wave(it["audio_path"], fe) for it in items["val"]]
    best_val = None
    best_step = 0
    final_step = 0
    if mode != "zs":
        train_ids = [it["utt_id"] for it in items["train"]]
        train_by_id = {it["utt_id"]: (it, tg) for it, tg in zip(items["train"], train_targets)}
        steps_per_epoch = int(math.ceil(len(train_ids) / 16.0))
        total_steps = steps_per_epoch * args.max_epochs
        opt = build_ctc_optimizer(model, new_head,
                                  backbone_lr=args.backbone_lr, head_lr=args.head_lr,
                                  weight_decay=0.01, betas=(0.9, 0.999))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_scale(s, total_steps, 0.10))
        micro, accum = args.micro_batch, args.grad_accum
        if micro <= 0 or accum <= 0:
            micro = 2 if total_params > 300_000_000 else 4
            accum = max(1, 16 // micro)
        if micro * accum != 16:
            raise ValueError("micro_batch * grad_accum must equal 16")
        steps_per_eval = max(1, steps_per_epoch // 2)
        patience = 0
        step = 0
        for epoch in range(args.max_epochs):
            if args.max_session_seconds and time.time() - t0 > args.max_session_seconds:
                raise TimeoutError("ctc session budget exceeded")
            order = epoch_order(train_ids, SEED, epoch)
            for s in range(steps_per_epoch):
                step += 1
                ids = order[s * 16:(s + 1) * 16]
                if not ids:
                    step -= 1
                    break
                waves = {u: _native_wave(train_by_id[u][0]["audio_path"], fe) for u in ids}
                if short:
                    # Same effective batch and epoch shuffle, less within-micro padding.
                    ids.sort(key=lambda u: waves[u].numel())
                def loss_fn(sub, use_amp):
                    wavs = [waves[u] for u in sub]
                    tg = [train_by_id[u][1] for u in sub]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        return _ctc_loss_batch(model, wavs, tg, device, blank_id)
                _ctc_update(model, opt, trainable, scaler, ids, micro, loss_fn, stats)
                sched.step()
                final_step = stats["successful_updates"]
                if final_step != step or sched.last_epoch != final_step:
                    raise RuntimeError("CTC update counter drift")
                if step % steps_per_eval == 0 or step == total_steps:
                    decoded = []
                    vl = _ctc_eval_loss(model, val_wavs, val_targets, device, decoded=decoded)
                    hyps = {it["utt_id"]: decode_ctc_ids(row, id_to_token)
                            for it, row in zip(items["val"], decoded, strict=True)}
                    met = summarize_hyps(hyps, items["val"])
                    record = dict(step=step, val_ctc=round(vl, 6),
                                  control_wer=met["control_macro_wer"],
                                  control_cer=met["control_macro_cer"],
                                  patient_wer=met["patient_macro_wer"],
                                  control_empty=met["control"].get("empty_rate"),
                                  blank_rate=round(sum(q.count(0) for q in decoded) /
                                                   sum(map(len, decoded)), 6), **stats)
                    history.append(record)
                    print("[ctc-val] " + json.dumps(record), flush=True)
                    if best_val is None or vl < best_val - 1e-9:
                        best_val = vl
                        best_step = step
                        patience = 0
                        tmp = best_path.with_suffix(f".{os.getpid()}.tmp")
                        torch.save(model.state_dict(), tmp)
                        os.replace(tmp, best_path)
                    else:
                        patience += 1
                        if patience >= args.patience:
                            break
            if patience >= args.patience:
                break
        if best_step <= 0 or not best_path.is_file():
            raise RuntimeError("no verified best checkpoint for this run")
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        restored = _ctc_eval_loss(model, val_wavs, val_targets, device)
        if not math.isclose(best_val, restored, rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError("restored best CTC loss differs from selected loss")
        best_val = restored
    else:
        best_val = _ctc_eval_loss(model, val_wavs, val_targets, device)

    peak_mb = 0.0
    if device.startswith("cuda"):
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    hyp_texts = _ctc_greedy_decode(model, val_wavs, id_to_token, device)
    eos_out = {"0.0": summarize_hyps(
        {it["utt_id"]: h for it, h in zip(items["val"], hyp_texts)}, items["val"])}
    report = _base_report(args, "ctc", "greedy_ctc", total_params, trainable_params,
                          best_val, best_step, final_step, peak_mb, time.time() - t0,
                          eos_out)
    report["wer_delta3"] = None
    report["wer_delta5"] = None
    report["ctc_head"] = "new_char_head" if new_head else "pretrained_reused"
    report["backbone_lr"] = float(args.backbone_lr)
    report["head_lr"] = float(args.head_lr) if new_head else None
    report["warmup_fraction"] = 0.10
    report["feature_extractor_frozen"] = True
    report["rms_normalization"] = False
    report["native_do_normalize"] = bool(fe.do_normalize)
    report["send_attention_mask"] = bool(fe.return_attention_mask)
    report.update(stats, eval_history=history, ctc_short_words=short, ctc_reduction="mean",
                  mask_time_prob=model.config.mask_time_prob,
                  layerdrop=model.config.layerdrop,
                  attention_dropout=model.config.attention_dropout)
    report["eos_deltas"] = [0.0]
    report["resample_hz"] = 16000
    return report


def _base_report(args, family, decoding_mode, total_params, trainable_params,
                 val_loss, best_step, final_step, peak_mb, elapsed_s, eos_out):
    def wer(delta, cohort="patient"):
        e = eos_out.get(str(float(delta))) or {}
        return e.get(cohort + "_macro_wer") if e else None
    def cer(delta, cohort="patient"):
        e = eos_out.get(str(float(delta))) or {}
        return e.get(cohort + "_macro_cer") if e else None
    return {
        "schema_version": "1.0",
        "experiment": "EXP003_TABLE2A",
        "family": family, "model_id": args.model_id, "mode": args.mode,
        "fold": args.fold, "hardware": args.hardware, "precision": args.precision,
        "decoding_mode": decoding_mode,
        "seed": SEED, "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "val_loss": None if val_loss is None else round(float(val_loss), 6),
        "best_step": int(best_step), "final_step": int(final_step),
        "peak_vram_mb": peak_mb, "elapsed_s": round(float(elapsed_s), 2),
        "eos_deltas": list(args.eos_deltas),
        "patient_wer_delta0": wer(0.0), "patient_wer_delta3": wer(3.0),
        "patient_wer_delta5": wer(5.0),
        "control_wer_delta0": wer(0.0, "control"),
        "control_wer_delta3": wer(3.0, "control"),
        "control_wer_delta5": wer(5.0, "control"),
        "patient_cer_delta0": cer(0.0), "patient_cer_delta3": cer(3.0),
        "patient_cer_delta5": cer(5.0),
        "control_cer_delta0": cer(0.0, "control"),
        "control_cer_delta3": cer(3.0, "control"),
        "control_cer_delta5": cer(5.0, "control"),
        "metrics_by_delta": eos_out,
        "deidentified": True,
        "note": "aggregate metrics only; no raw transcripts/audio/real speaker ids",
    }


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=("whisper", "ctc"), required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--fold", choices=("fold_05", "fold_08"), required=True)
    ap.add_argument("--mode", choices=("zs", "lora", "ft"), required=True)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold-csv", required=True)
    ap.add_argument("--reserved", action="append", required=True)
    ap.add_argument("--bundle-sha-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hardware", default="Kaggle-T4")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--eos-deltas", default="0,3,5")
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--ctc-short-words", action="store_true",
                    help="HuBERT/WavLM FT only: disable SpecAugment/LayerDrop, group similar lengths")
    ap.add_argument("--max-session-seconds", type=float, default=30600.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.eos_deltas = tuple(float(x) for x in args.eos_deltas.split(",") if x.strip() != "")
    device = str(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    items = load_whitelist(args)
    if args.seed != SEED:
        raise SystemExit(f"seed is locked to {SEED}")
    if bool(args.micro_batch) != bool(args.grad_accum) or min(args.micro_batch, args.grad_accum) < 0:
        raise ValueError("set both micro-batch and grad-accum, or neither")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    # Linux Kaggle: serialize by logical unit, including the report and best.pt.
    import fcntl
    path = unit_best_path(args.out_dir, args.family, args.model_id, args.fold, args.mode)
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.family == "whisper":
            report = run_whisper(args, items, device)
        else:
            report = run_ctc(args, items, device)
        report["bundle_sha256"] = args.bundle_sha256
        slug = str(args.model_id).replace("/", "__").replace(" ", "_")
        out_path = args.out_dir / f"table2a_{args.family}_{slug}_{args.fold}_{args.mode}.json"
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
    print("[table2a] " + json.dumps({k: report[k] for k in (
        "family", "model_id", "mode", "fold", "hardware", "precision",
        "total_params", "trainable_params", "val_loss", "best_step", "final_step",
        "patient_wer_delta0", "patient_wer_delta3", "patient_wer_delta5")},
        ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
