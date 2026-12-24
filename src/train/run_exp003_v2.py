"""EXP003 v2.0 library/CLI (new file; src/train/run_exp003_d1.py is untouched).

Pure-CPU config validation helper + shared training/eval/report utilities used by
the conditional single-T4 smoke (scripts/exp003_v2_smoke.py) and the CPU tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "experiments/exp_003_innovation/exp003_v2_config.yaml"
PINNED_CONFIG_SHA256 = "8f5256a23134eba57c8dcce2a2bf47013525a24afc8e73388620ed7d155c5f28"  # updated below
LOCKED_MAX_NEW_TOKENS = 64
PRECISIONS_V2 = ("fp16", "bf16", "fp32")
LOCKED_SEED = 42
GRAD_ACCUM = 4
MICRO_BATCH = 4
EFFECTIVE_BATCH = 16
ENCODER_FRAMES = 1500

BENCH_SPEAKERS = {
    # synthetic smoke speakers (never real patients): severity + cohort
    "SPK_901": {"severity": "mild", "cohort": "dysarthric"},
    "SPK_902": {"severity": "moderate", "cohort": "dysarthric"},
    "SPK_903": {"severity": "severe", "cohort": "dysarthric"},
    "SPK_904": {"severity": "profound", "cohort": "dysarthric"},
    "SPK_905": {"severity": "control", "cohort": "control"},
    "SPK_911": {"severity": "moderate", "cohort": "dysarthric"},
    "SPK_912": {"severity": "severe", "cohort": "dysarthric"},
    "SPK_913": {"severity": "mild", "cohort": "dysarthric"},
    "SPK_914": {"severity": "profound", "cohort": "dysarthric"},
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_pinned_config(path=None) -> tuple:
    import yaml

    p = Path(path).resolve() if path else CONFIG_PATH.resolve()
    if p != CONFIG_PATH.resolve():
        raise SystemExit(f"only the frozen v2 config {CONFIG_PATH.name} is accepted")
    data = CONFIG_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINNED_CONFIG_SHA256:
        raise SystemExit(f"v2 config sha256 mismatch: {digest} != {PINNED_CONFIG_SHA256}")
    raw = yaml.safe_load(data.decode("utf-8"))
    train = raw.get("training", {})
    if int(train.get("max_new_tokens", train.get("generation", {}).get("max_new_tokens", -1))) != LOCKED_MAX_NEW_TOKENS:
        raise SystemExit("v2 max_new_tokens drift")
    if int(raw.get("seed", -1)) != LOCKED_SEED:
        raise SystemExit("v2 seed drift")
    return raw, digest


def lr_scale(step: int, total_steps: int, warmup_fraction: float) -> float:
    warmup = int(round(total_steps * warmup_fraction))
    if warmup > 0 and step <= warmup:
        return step / warmup
    if warmup >= total_steps:
        return 0.0
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_v2_model(model_dir, variant: str, seed: int = 42, device: str = "cpu"):
    from transformers import WhisperForConditionalGeneration
    from src.models.exp003_v2_adapters import assert_expected_params, inject_v2

    base = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32)
    handle = inject_v2(base, variant, seed=seed)
    n = assert_expected_params(base, variant)
    handle["trainable_params"] = n
    base.to(device)
    return base


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def make_optimizer(model, lr: float = 1e-4, betas=(0.9, 0.999), weight_decay: float = 0.01):
    return torch.optim.AdamW(trainable_parameters(model), lr=lr, betas=tuple(betas),
                             weight_decay=float(weight_decay))


def make_scheduler(opt, total_steps: int, warmup_fraction: float = 0.10):
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_scale(s, total_steps, warmup_fraction))


def amp_dtype_for(precision: str):
    """CUDA autocast dtype for the training forward; eval stays FP32."""
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp32":
        return None
    raise ValueError(f"unknown precision {precision!r}")


def make_scaler(precision: str, device: str):
    if precision == "fp16":
        return torch.amp.GradScaler("cuda" if str(device).startswith("cuda") else "cpu")
    if precision == "bf16":
        return None  # bf16 has fp32 exponent range; no GradScaler needed
    return None


def param_report(model) -> dict:
    from src.models.exp003_v2_adapters import param_breakdown

    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return {"trainable_params": int(tr), "total_params": int(tot),
            "breakdown": param_breakdown(model)}


def count_nonfinite(obj) -> int:
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    return 0


def _pad_labels(label_lists, pad_id=-100):
    mx = max(len(x) for x in label_lists)
    lab = torch.full((len(label_lists), mx), pad_id, dtype=torch.long)
    for i, s in enumerate(label_lists):
        lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return lab


def make_train_loss_fn(model, tok, device: str, precision: str, routable_engine=None,
                       micro_batch: int = MICRO_BATCH, grad_accum: int = GRAD_ACCUM):
    """loss_fn(batch) for synthetic batches; micro-batch x grad_accum split."""
    from src.models.exp003_v2_adapters import valid_frame_mask_from_samples, v2_forward

    def loss_fn(batch):
        micros = [list(batch[g::grad_accum]) for g in range(grad_accum)]
        micros = [m for m in micros if m]
        total = None
        routes = routable_engine.routes if routable_engine is not None else {}
        amp_dtype = amp_dtype_for(precision)
        use_amp = amp_dtype is not None and str(device).startswith("cuda")
        for sub in micros:
            feats = torch.stack([it["features"] for it in sub]).to(device)
            labs = _pad_labels([it["labels"] for it in sub]).to(device)
            mask = valid_frame_mask_from_samples([it["sample_count"] for it in sub],
                                                 ENCODER_FRAMES).to(device)
            with v2_forward(valid_mask=mask, routes=routes):
                if use_amp:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        out = model(input_features=feats, labels=labs)
                else:
                    out = model(input_features=feats, labels=labs)
            loss = out.loss
            total = loss if total is None else total + loss
        return total / float(len(micros))

    return loss_fn


def evaluate_v2(model, val_items, tok, device: str, intervention=None,
                collect_stats: bool = True, max_new_tokens: int = LOCKED_MAX_NEW_TOKENS,
                generate_batch: int = 4):
    """Real fp32 eval: val CE (teacher-forced), generate(64), WER & router telemetry."""
    from src.eval import dsr_metrics as M
    from src.models.exp003_v2_adapters import (summarize_stats,
                                               valid_frame_mask_from_samples, v2_forward)

    model.eval()
    stats = {} if collect_stats else None
    tot_loss, tot_tok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_items), generate_batch):
            sub = val_items[i:i + generate_batch]
            feats = torch.stack([it["features"] for it in sub]).to(device)
            labs = _pad_labels([it["labels"] for it in sub]).to(device)
            mask = valid_frame_mask_from_samples([it["sample_count"] for it in sub],
                                                 ENCODER_FRAMES).to(device)
            with v2_forward(valid_mask=mask, intervention=intervention, stats=stats):
                out = model(input_features=feats, labels=labs)
            n = int((labs != -100).sum().item())
            tot_loss += float(out.loss.item()) * n
            tot_tok += max(n, 1)
    val_ce = tot_loss / max(tot_tok, 1)

    hyps = []
    with torch.no_grad():
        for i in range(0, len(val_items), generate_batch):
            sub = val_items[i:i + generate_batch]
            feats = torch.stack([it["features"] for it in sub]).to(device)
            mask = valid_frame_mask_from_samples([it["sample_count"] for it in sub],
                                                 ENCODER_FRAMES).to(device)
            with v2_forward(valid_mask=mask, intervention=intervention):
                seq = model.generate(feats, max_new_tokens=int(max_new_tokens),
                                     num_beams=1, do_sample=False)
            texts = tok.batch_decode(seq, skip_special_tokens=True)
            hyps.extend([t.strip() for t in texts])

    per_speaker = {}
    rows = []
    for it, hyp in zip(val_items, hyps):
        ref_n = M.dsr_normalize(it["ref_text"])
        hyp_n = M.dsr_normalize(hyp)
        e, n = M.wer_counts(ref_n, hyp_n)
        rows.append({"spk_anon": it["speaker"], "severity": it["severity"],
                     "cohort": it["cohort"], "edits": int(e), "ref_words": int(n),
                     "ref_norm": ref_n, "hyp_norm": hyp_n})
    spk_keys = sorted({r["spk_anon"] for r in rows})
    for spk in spk_keys:
        rs = [r for r in rows if r["spk_anon"] == spk]
        ed = sum(r["edits"] for r in rs)
        rw = sum(r["ref_words"] for r in rs)
        per_speaker[spk] = {"wer": round(ed / max(rw, 1), 6), "edits": int(ed),
                            "ref_words": int(rw),
                            "severity": rs[0]["severity"], "cohort": rs[0]["cohort"]}
    sev = {}
    for s in ("mild", "moderate", "severe", "profound", "control"):
        spks = [k for k, v in per_speaker.items() if v["severity"] == s]
        if spks:
            sev[s] = {"speakers": spks,
                      "macro_wer": round(sum(per_speaker[k]["wer"] for k in spks) / len(spks), 6),
                      "edits": int(sum(per_speaker[k]["edits"] for k in spks)),
                      "ref_words": int(sum(per_speaker[k]["ref_words"] for k in spks))}
    pat = [k for k, v in per_speaker.items() if v["cohort"] == "dysarthric"]
    ctl = [k for k, v in per_speaker.items() if v["cohort"] == "control"]
    patient_macro = (sum(per_speaker[k]["wer"] for k in pat) / len(pat)) if pat else None
    control_macro = (sum(per_speaker[k]["wer"] for k in ctl) / len(ctl)) if ctl else None
    out = {
        "val_ce_loss": round(float(val_ce), 6),
        "val_patient_macro_wer": round(float(patient_macro), 6) if patient_macro is not None else None,
        "val_control_macro_wer": round(float(control_macro), 6) if control_macro is not None else None,
        "per_speaker_wer": per_speaker,
        "per_severity_wer": sev,
        "edit_ref_counts": {"edits": int(sum(r["edits"] for r in rows)),
                            "ref_words": int(sum(r["ref_words"] for r in rows))},
        "n_utterances": len(rows),
        "hypotheses": hyps,
    }
    if collect_stats:
        summ = summarize_stats(stats or {})
        out["router_stats"] = summ
        out["per_layer_valid_frames"] = {k: v.get("n_valid_frames") for k, v in summ.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP003 v2.0 config / parameter check (CPU)")
    ap.add_argument("--check-config", action="store_true")
    ap.add_argument("--print-version", action="store_true")
    args = ap.parse_args(argv)
    if args.print_version:
        print(json.dumps({"experiment": "EXP003", "version": "v2.0",
                          "config": str(CONFIG_PATH)}, ensure_ascii=False))
        return 0
    raw, digest = load_pinned_config(None)
    print(json.dumps({"config_sha256": digest, "seed": raw.get("seed"),
                      "lock_max_new_tokens": LOCKED_MAX_NEW_TOKENS,
                      "expected_trainable_params": raw.get("expected_trainable_params")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
