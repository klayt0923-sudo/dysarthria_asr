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
    """R2: per non-empty micro-batch scaled loss + IMMEDIATE .backward().

    No 4-micro-batch computation graph is kept alive.  Non-finite loss aborts
    BEFORE backward (R4.1).  The returned scalar is detached: EngineV2 detects
    `loss.requires_grad == False` and takes its external-backward path (unscale /
    clip / finite-gate / optimizer.step).
    """
    from src.models.exp003_v2_adapters import (valid_frame_mask_from_samples,
                                              v2_forward)
    from src.train.engine_v2 import NonFiniteLossError

    def loss_fn(batch):
        micros = [list(batch[g::grad_accum]) for g in range(grad_accum)]
        micros = [m for m in micros if m]
        n = max(1, len(micros))
        scaler = getattr(routable_engine, "scaler", None)
        routes = routable_engine.routes if routable_engine is not None else {}
        amp_dtype = amp_dtype_for(precision)
        use_amp = amp_dtype is not None and str(device).startswith("cuda")
        total = 0.0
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
            if not bool(torch.isfinite(loss.detach().float())):
                raise NonFiniteLossError(
                    f"non-finite training loss ({precision}) before backward")
            scaled = loss / float(n)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total += float(loss.detach().float().item())
        return torch.tensor(total / float(n), dtype=torch.float32)

    return loss_fn


def evaluate_val_ce(model, val_items, device: str, max_batch: int = 8) -> dict:
    """FP32 validation CE only (for 0.5-epoch patience=4 selection; no generate).

    Restores the incoming train/eval mode in finally (protects V0 dropout=0.05).
    """
    from src.models.exp003_v2_adapters import (valid_frame_mask_from_samples,
                                               v2_forward)

    was_training = model.training
    model.eval()
    try:
        tot_loss, tot_tok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_items), max_batch):
                sub = val_items[i:i + max_batch]
                feats = torch.stack([it["features"] for it in sub]).to(device)
                labs = _pad_labels([it["labels"] for it in sub]).to(device)
                mask = valid_frame_mask_from_samples(
                    [it["sample_count"] for it in sub], ENCODER_FRAMES).to(device)
                with v2_forward(valid_mask=mask):
                    out = model(input_features=feats, labels=labs)
                n = int((labs != -100).sum().item())
                tot_loss += float(out.loss.item()) * n
                tot_tok += max(n, 1)
        return {"val_ce_loss": round(tot_loss / max(tot_tok, 1), 6),
                "n_utterances": len(val_items)}
    finally:
        model.train(was_training)


class EvalAlignmentError(RuntimeError):
    """Prediction count / utt_id set mismatch (R6: no silent zip truncation)."""


def assert_prediction_alignment(input_ids, predicted_ids) -> bool:
    """Strict 1:1 alignment; raises instead of silently truncating."""
    input_ids = list(input_ids)
    predicted_ids = list(predicted_ids)
    if len(predicted_ids) != len(input_ids):
        raise EvalAlignmentError(
            f"prediction count {len(predicted_ids)} != input count {len(input_ids)}")
    if len(set(input_ids)) != len(input_ids):
        raise EvalAlignmentError("duplicate utt_id in input list")
    if set(predicted_ids) != set(input_ids):
        miss = sorted(set(input_ids) - set(predicted_ids))[:3]
        extra = sorted(set(predicted_ids) - set(input_ids))[:3]
        raise EvalAlignmentError(f"utt_id set mismatch missing={miss} extra={extra}")
    if len(set(predicted_ids)) != len(predicted_ids):
        raise EvalAlignmentError("duplicate utt_id in predictions")
    return True


def evaluate_v2(model, val_items, tok, device: str, intervention=None,
                collect_stats: bool = True, max_new_tokens: int = LOCKED_MAX_NEW_TOKENS,
                generate_batch: int = 4):
    """Real fp32 eval: val CE, generate(64), WER & router telemetry.

    R6 hardening: NO raw hypothesis text is ever returned or written; per-speaker
    records are exactly {spk_anon, edits, ref_words, wer, utterance_count};
    prediction/utt_id alignment is asserted (never a silent zip truncation);
    the incoming train/eval mode is restored in a finally block (protects V0
    dropout=0.05 after evaluation).
    """
    from src.eval import dsr_metrics as M
    from src.models.exp003_v2_adapters import (summarize_stats,
                                               valid_frame_mask_from_samples, v2_forward)

    ids = []
    for it in val_items:
        uid = it.get("utt_id")
        if not isinstance(uid, str) or not uid:
            raise EvalAlignmentError("every val item requires a non-empty utt_id")
        ids.append(uid)
    if len(set(ids)) != len(ids):
        raise EvalAlignmentError("duplicate utt_id in val_items")
    was_training = model.training
    model.eval()
    try:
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

        pairs = []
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
                if len(texts) != len(sub):
                    raise EvalAlignmentError(
                        f"generate returned {len(texts)} texts for {len(sub)} inputs")
                for it, t in zip(sub, texts):
                    pairs.append((it["utt_id"], str(t).strip()))
        if len(pairs) != len(val_items):
            raise EvalAlignmentError("prediction count mismatch after decode")
        pred_ids = [uid for uid, _ in pairs]
        assert_prediction_alignment(ids, pred_ids)
        hyp_by_id = {uid: hyp for uid, hyp in pairs}

        per_speaker_rows = {}
        rows = []
        for it in val_items:
            ref_n = M.dsr_normalize(it["ref_text"])
            hyp_n = M.dsr_normalize(hyp_by_id[it["utt_id"]])
            e, n = M.wer_counts(ref_n, hyp_n)
            spk = it["speaker"]
            rows.append({"spk_anon": spk, "severity": it["severity"],
                         "cohort": it["cohort"], "edits": int(e), "ref_words": int(n)})
            per_speaker_rows.setdefault(spk, []).append(rows[-1])
        per_speaker = {}
        speaker_meta = {}
        for spk in sorted(per_speaker_rows):
            rs = per_speaker_rows[spk]
            ed = int(sum(r["edits"] for r in rs))
            rw = int(sum(r["ref_words"] for r in rs))
            # R6:匿名 spk_anon、edits、ref_words、wer、utterance_count ONLY
            per_speaker[spk] = {"spk_anon": spk, "edits": ed, "ref_words": rw,
                                "wer": round(ed / max(rw, 1), 6),
                                "utterance_count": len(rs)}
            speaker_meta[spk] = {"severity": rs[0]["severity"], "cohort": rs[0]["cohort"]}
        sev = {}
        for sname in ("mild", "moderate", "severe", "profound", "control"):
            spks = [k for k, m in speaker_meta.items() if m["severity"] == sname]
            if spks:
                sev[sname] = {
                    "speakers": spks,
                    "macro_wer": round(sum(per_speaker[k]["wer"] for k in spks) / len(spks), 6),
                    "edits": int(sum(per_speaker[k]["edits"] for k in spks)),
                    "ref_words": int(sum(per_speaker[k]["ref_words"] for k in spks)),
                    "utterance_count": int(sum(per_speaker[k]["utterance_count"] for k in spks))}
        pat = [k for k, m in speaker_meta.items() if m["cohort"] == "dysarthric"]
        ctl = [k for k, m in speaker_meta.items() if m["cohort"] == "control"]
        patient_macro = (sum(per_speaker[k]["wer"] for k in pat) / len(pat)) if pat else None
        control_macro = (sum(per_speaker[k]["wer"] for k in ctl) / len(ctl)) if ctl else None
        out = {
            "val_ce_loss": round(float(val_ce), 6),
            "val_patient_macro_wer": round(float(patient_macro), 6) if patient_macro is not None else None,
            "val_control_macro_wer": round(float(control_macro), 6) if control_macro is not None else None,
            "per_speaker_wer": per_speaker,
            "speaker_meta": speaker_meta,
            "per_severity_wer": sev,
            "edit_ref_counts": {"edits": int(sum(r["edits"] for r in rows)),
                                "ref_words": int(sum(r["ref_words"] for r in rows))},
            "n_utterances": len(rows),
        }
        if collect_stats:
            summ = summarize_stats(stats or {})
            out["router_stats"] = summ
            out["per_layer_valid_frames"] = {k: v.get("n_valid_frames") for k, v in summ.items()}
        return out
    finally:
        model.train(was_training)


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
