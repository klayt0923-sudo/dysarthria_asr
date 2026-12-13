"""EXP001 Gate B — single-fold, minimal-step GPU smoke.

Purpose: prove the whole pipeline runs end to end on a real GPU, produce genuine
timing/memory numbers, and close the B-4 (constrained decoding) and B-6
(recompute loop) gate items. It is **not** a scientific result: every number here
comes from ~12 optimiser steps on 48 utterances and a 100-utterance evaluation
subset out of 21,381.

Design notes
------------
* Runs entirely on ``CUDA_VISIBLE_DEVICES`` as given; this script never selects a
  device by index itself and never touches another project's GPU.
* LoRA forwards go through ``peft_model.base_model.model``: PEFT's seq2seq wrapper
  assumes a T5/BART signature and always passes ``input_ids``, which Whisper
  rejects.
* ``language`` / ``task`` are **not** passed to ``generate``: for an English-only
  checkpoint transformers raises ``ValueError``. SPEC v1.2 §6.3 said otherwise and
  was wrong; that correction is carried in the Gate B report.
* Predictions are written **outside the repository** and never committed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.audits.common import build_speaker_map, load_salt, parse_filename  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402

# ---- frozen EXP001 hyper-parameters (SPEC v1.2 §3) ------------------------
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "v_proj"]
LR = 1e-5
MAX_NEW_TOKENS = 16
BATCH = 4
INFER_BATCH = 8
BASE_VOCAB = 50257          # tokens below this are ordinary text tokens
END = -1                    # trie marker: a word may end here
SYSTEMS = ["B0", "B1", "B2", "B3"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_manifest(path) -> dict:
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "5" not in (r["mics"] or "").split():
                continue
            rows[r["utt_id"]] = r
    return rows


def build_audio_index(roots, anon_map) -> dict:
    idx = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for spkdir in sorted(p for p in root.iterdir() if p.is_dir()):
            for wav in spkdir.glob("*_M5.wav"):
                try:
                    rec = parse_filename(wav.name)
                except Exception:  # noqa: BLE001
                    continue
                anon = anon_map.get(rec["spk"])
                if anon:
                    idx[(anon, rec["block"], rec["prompt_id"])] = wav
    return idx


def load_fold(folds_csv, fold_id) -> dict:
    roles, val_ctl = {}, set()
    with open(folds_csv, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["fold_id"] != fold_id:
                continue
            roles[r["spk_anon"]] = r["role"]
            if r["role"] == "val" and r["cohort"] == "control":
                val_ctl.add(r["spk_anon"])
    if not roles:
        raise SystemExit(f"fold {fold_id!r} not found")
    return {"role": roles, "val_control": val_ctl}


def pick(manifest, audio_index, speakers, rng, n, name):
    """Seeded sample of utterances restricted to a speaker set."""
    cand = [u for u, r in manifest.items()
            if r["spk_anon"] in speakers and (r["spk_anon"], r["block"], r["prompt_id"]) in audio_index]
    cand.sort()
    if not cand:
        raise SystemExit(f"no audio for subset {name}")
    rng.shuffle(cand)
    return cand[:min(n, len(cand))]


# ---------------------------------------------------------------------------
# Constrained decoding
# ---------------------------------------------------------------------------
def build_trie(tokenizer, words):
    """Prefix trie over the lexicon, in both bare and leading-space surface forms.

    NOTE: nodes are inserted with ``setdefault``. An earlier version *traversed*
    with ``.get()`` and therefore built an empty trie, which silently forced EOT
    at step 0 — the B-4 assertion caught it, which is exactly why it exists.
    """
    trie = {}
    for w in words:
        for text in (w, " " + w):
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if not ids:
                continue
            node = trie
            for t in ids:
                node = node.setdefault(t, {})
            node[END] = True
    return trie


def make_allowed_fn(trie, eot_id):
    def allowed(batch_id, input_ids):
        seq = [t for t in input_ids.tolist() if t < BASE_VOCAB]
        node = trie
        for t in seq:
            nxt = node.get(t)
            if not isinstance(nxt, dict):
                return [eot_id]
            node = nxt
        out = [k for k in node if k != END]
        if END in node:
            out.append(eot_id)
        return out or [eot_id]
    return allowed


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_model(model_dir, system):
    base = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32)
    if system in ("B1", "B2"):
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, bias="none",
                         task_type="SEQ_2_SEQ_LM")
        wrapped = get_peft_model(base, cfg)
        return wrapped.base_model.model          # safe forward path (see module docstring)
    return base


def trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Gate B single-fold GPU smoke")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--vocab", required=True, help="dsr_vocab_freq.csv.gz (449 words)")
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--fold", default="fold_00")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--train-samples", type=int, default=48)
    ap.add_argument("--val-samples", type=int, default=40)
    ap.add_argument("--test-samples", type=int, default=60)
    ap.add_argument("--ctrl-diag-samples", type=int, default=16)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pred-out", required=True)
    ap.add_argument("--report-out", required=True)
    args = ap.parse_args(argv)

    t_start = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("CUDA not visible — aborting (this is the GPU smoke)")

    gpu_index = int(os.environ.get("CUDA_VISIBLE_DEVICES", "-1").split(",")[0])
    gpu_name = torch.cuda.get_device_name(0)

    assertions = []

    def chk(name, ok, detail):
        assertions.append({"assertion": name, "passed": bool(ok), "detail": detail})

    # ---- data ----------------------------------------------------------
    manifest = load_manifest(args.manifest)
    real_speakers = set()
    for root in args.audio_root:
        p = Path(root)
        if p.is_dir():
            real_speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon_map = build_speaker_map(real_speakers, load_salt())
    audio_index = build_audio_index(args.audio_root, anon_map)
    fold = load_fold(args.folds, args.fold)
    roles = fold["role"]

    train_speakers = {s for s, r in roles.items() if r == "train"}
    train_ctrl = {s for s in train_speakers if manifest_any_cohort(manifest, s) == "control"}
    val_speakers = {s for s, r in roles.items() if r == "val"}
    test_speakers = {s for s, r in roles.items() if r == "test"}

    rng = random.Random(args.seed)
    val_ids = pick(manifest, audio_index, val_speakers, rng, args.val_samples, "val")
    test_ids = pick(manifest, audio_index, test_speakers, rng, args.test_samples, "test")
    ctrl_diag_ids = pick(manifest, audio_index, fold["val_control"], rng,
                         args.ctrl_diag_samples, "ctrl_diag")
    train_mixed = pick(manifest, audio_index, train_speakers, rng, args.train_samples, "train_mixed")
    train_ctrl_only = pick(manifest, audio_index, train_ctrl, rng, args.train_samples, "train_ctrl")

    # ---- features ------------------------------------------------------
    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eot_id = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    words = []
    with gzip.open(args.vocab, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("word"):
                words.append(r["word"].strip().lower())
    words = sorted(set(words))
    trie = build_trie(tok, words)
    allowed_fn = make_allowed_fn(trie, eot_id)

    feats, labels, texts = {}, {}, {}
    for utt in set(val_ids + test_ids + ctrl_diag_ids + train_mixed + train_ctrl_only):
        path = audio_index[(manifest[utt]["spk_anon"], manifest[utt]["block"], manifest[utt]["prompt_id"])]
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        feats[utt] = proc.feature_extractor(x, sampling_rate=sr,
                                            return_tensors="pt").input_features[0]
        word = (manifest[utt]["word"] or "").strip()
        texts[utt] = word
        labels[utt] = tok(word).input_ids

    def stack(ids):
        return torch.stack([feats[u] for u in ids]).to(device)

    def collate_train(ids):
        f = stack(ids)
        seqs = [labels[u] for u in ids]
        mx = max(len(s) for s in seqs)
        lab = torch.full((len(seqs), mx), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        return f, lab.to(device)

    # ---- inference -----------------------------------------------------
    def infer(model, ids, constrain):
        outs = []
        model.eval()
        for i in range(0, len(ids), INFER_BATCH):
            chunk = ids[i:i + INFER_BATCH]
            kw = dict(max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
            if constrain:
                kw["prefix_allowed_tokens_fn"] = allowed_fn
            with torch.no_grad():
                seq = model.generate(stack(chunk), **kw)
            outs.extend(tok.batch_decode(seq, skip_special_tokens=True))
        return [o.strip() for o in outs]

    predictions = []
    per_system = {}
    gpu_peaks = {}

    for system in SYSTEMS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_sys = time.time()
        model = make_model(args.model_dir, system).to(device)
        info = {}

        # ---- zero-init equivalence on GPU (B1 only, two independent copies)
        if system == "B1":
            ref = WhisperForConditionalGeneration.from_pretrained(
                str(args.model_dir), local_files_only=True, dtype=torch.float32).to(device).eval()
            probe_ids = train_mixed[:2]
            dec = torch.full((len(probe_ids), 1), model.config.decoder_start_token_id,
                             dtype=torch.long, device=device)
            with torch.no_grad():
                a = ref(input_features=stack(probe_ids), decoder_input_ids=dec).logits
                b = model(input_features=stack(probe_ids), decoder_input_ids=dec).logits
            dmax = float((a - b).abs().max().item())
            chk("lora_zero_init_equivalence_gpu", dmax < 1e-6,
                f"max|logit(base)-logit(lora_B=0)| = {dmax:.3e} on cuda")
            del ref, a, b
            torch.cuda.empty_cache()

        # ---- training ---------------------------------------------------
        info["steps"] = 0
        info["step_times_s"] = []
        if system != "B0":
            train_ids = train_ctrl_only if system == "B1" else train_mixed
            opt = torch.optim.AdamW(trainable_params(model), lr=LR)
            model.train()
            info["n_trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            info["n_total_params"] = int(sum(p.numel() for p in model.parameters()))
            for step in range(args.steps):
                batch = [train_ids[(step * BATCH + k) % len(train_ids)] for k in range(BATCH)]
                f, lab = collate_train(batch)
                t0 = time.time()
                loss = model(input_features=f, labels=lab).loss
                loss.backward()

                if step == 0:
                    if system in ("B1", "B2"):
                        frozen_bad = [n for n, p in model.named_parameters()
                                      if not p.requires_grad and p.grad is not None]
                        chk(f"{system}_frozen_params_grad_none", not frozen_bad,
                            f"{len(frozen_bad)} frozen param(s) had a gradient")
                    bad = []
                    for n, p in model.named_parameters():
                        if p.grad is not None and not torch.isfinite(p.grad).all():
                            bad.append(n)
                    chk(f"{system}_grads_finite", not bad,
                        f"{len(bad)} parameter(s) had NaN/Inf gradient")

                opt.step()
                opt.zero_grad(set_to_none=True)
                dt = time.time() - t0
                info["step_times_s"].append(round(dt, 4))
                info["steps"] = step + 1
                if step == 0:
                    info["first_loss"] = round(float(loss.item()), 4)
                info["last_loss"] = round(float(loss.item()), 4)

        info["train_s"] = round(time.time() - t_sys, 3)

        # ---- B2 control-only diagnostic --------------------------------
        if system == "B2":
            t_d = time.time()
            hyp = infer(model, ctrl_diag_ids, constrain=False)
            wer = _macro_wer([(texts[u], h) for u, h in zip(ctrl_diag_ids, hyp)])
            info["b2_ctrl_val_diag_macro_wer"] = round(wer, 6)
            info["b2_ctrl_val_diag_n"] = len(ctrl_diag_ids)
            info["b2_ctrl_val_diag_s"] = round(time.time() - t_d, 3)

        # ---- evaluation ------------------------------------------------
        t_inf = time.time()
        eval_ids = val_ids + test_ids
        hyp_open = infer(model, eval_ids, constrain=False)
        hyp_closed = infer(model, eval_ids, constrain=True)
        info["infer_s"] = round(time.time() - t_inf, 3)
        info["n_infer_utterances"] = len(eval_ids)

        # The lexicon table holds raw surface forms ("roly-poly"); normalisation maps
        # hyphens to spaces, so membership must be tested in normalised space too.
        lexicon_norm = {M.dsr_normalize(w) for w in words}
        closed_norm = [M.dsr_normalize(h) for h in hyp_closed]
        empty_closed = [h for h in closed_norm if h == ""]
        out_of_lex = [h for h in closed_norm if h and h not in lexicon_norm]
        chk("closed_decode_nonempty", not empty_closed,
            f"{len(empty_closed)}/{len(closed_norm)} constrained outputs were empty")
        chk("closed_decode_within_lexicon", not out_of_lex,
            f"{len(out_of_lex)}/{len(closed_norm)} non-empty constrained outputs fell "
            f"outside the 449-word lexicon")

        for utt, ho, hc in zip(eval_ids, hyp_open, hyp_closed):
            rec = manifest[utt]
            ref = (rec["word"] or "").strip()
            rn = M.dsr_normalize(ref)
            raw_open, raw_closed = ho, hc
            hn = M.dsr_normalize(raw_open)
            hcn = M.dsr_normalize(raw_closed)
            ec, nc = M.cer_counts(rn, hn)
            ew, nw = M.wer_counts(rn, hn)
            predictions.append({
                "experiment_id": "EXP001",
                "protocol_id": "loso_15fold_v1_1",
                "system": system,
                "model_id": "openai/whisper-small.en",
                "decoder_id": "greedy_open_v1",
                "decoder_id_closed": "prefix_tree_closed_v1",
                "lexicon_id": "uaspeech_full_449",
                "normalizer": M.NORMALIZER_VERSION,
                "seed": args.seed,
                "fold_id": args.fold,
                "utt_id": utt,
                "spk_anon": rec["spk_anon"],
                "cohort": rec["cohort"],
                "severity_band": rec["severity_band"],
                "block": rec["block"],
                "prompt_id": rec["prompt_id"],
                "prompt_kind": rec["prompt_kind"],
                "word_length_chars": max(1, len(rn)),
                "mic": 5,
                "ref_text": ref,
                "hyp_text": raw_open,
                "hyp_text_closed": raw_closed,
                "ref_norm": rn,
                "hyp_norm": hn,
                "hyp_closed_norm": hcn,
                "n_ref_chars": nc,
                "n_ref_words": nw,
                "edits_char": ec,
                "edits_word": ew,
                "closed_exact_match": bool(hcn == rn),
            })

        gpu_peaks[system] = {
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        }
        info["total_s"] = round(time.time() - t_sys, 3)
        per_system[system] = info
        del model
        torch.cuda.empty_cache()

    # ---- write predictions (LOCAL ONLY) --------------------------------
    pred_path = Path(args.pred_out)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(pred_path, "wt", encoding="utf-8") as fh:
        for r in predictions:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- recompute from the text file alone (B-6) ----------------------
    from src.eval.recompute import recompute, load_lexicon_words
    lex_words = load_lexicon_words(args.vocab)
    recomputed = recompute(str(pred_path), args.folds, args.fold,
                           "uaspeech_full_449", lex_words)

    # cross-check the in-run per-utterance numbers against the recomputed ones
    diffs = []
    for system, entry in recomputed["systems"].items():
        for split in ("val", "test"):
            if split not in entry:
                continue
            rows = [r for r in predictions
                    if r["system"] == system and roles.get(r["spk_anon"]) == split]
            agg = M.aggregate_by_speaker(rows, "word")
            live = M.macro_mean(M.speaker_rates(agg))
            diffs.append(abs(live - entry[split]["macro_speaker_wer"]))
    max_diff = max(diffs) if diffs else 0.0
    chk("recompute_matches_inrun_macro_wer", max_diff < 1e-12,
        f"max |in-run - recomputed| macro WER = {max_diff:.3e}")

    # ---- timing extrapolation -----------------------------------------
    step_times = [t for s in per_system.values() for t in s.get("step_times_s", [])]
    mean_step = sum(step_times) / len(step_times) if step_times else float("nan")
    infer_total_s = sum(s.get("infer_s", 0) for s in per_system.values())
    infer_utts = sum(s.get("n_infer_utterances", 0) for s in per_system.values())
    per_utt_infer = infer_total_s / infer_utts if infer_utts else float("nan")

    TRAIN_UTTS_PER_FOLD = 17571
    TEST_UTTS_PER_FOLD = 750
    steps_per_fold = math.ceil(TRAIN_UTTS_PER_FOLD / BATCH)
    per_fold_train_h = steps_per_fold * mean_step / 3600.0
    per_fold_infer_h = (TEST_UTTS_PER_FOLD * 2 * per_utt_infer) / 3600.0
    per_fold_all_systems_h = per_fold_train_h * 3 + per_fold_infer_h * 4

    report = {
        "schema_version": "1.0",
        "report": "gate_b_smoke",
        "status": "ENGINEERING SMOKE ONLY — not a scientific result",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "commit_context": "EXP001 Gate A v1.2 frozen; Gate B single-fold smoke",
        "fold_id": args.fold,
        "seed": args.seed,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
            "gpu_index_visible": gpu_index,
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "device": device,
        },
        "configuration": {
            "systems": SYSTEMS,
            "lora": {"r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
                     "target_modules": LORA_TARGETS},
            "lr": LR, "batch_size": BATCH, "steps": args.steps,
            "max_new_tokens": MAX_NEW_TOKENS,
            "decoders": ["greedy_open_v1", "prefix_tree_closed_v1"],
            "lexicon_id": "uaspeech_full_449",
            "subsets": {
                "train_mixed": len(train_mixed), "train_control_only": len(train_ctrl_only),
                "val": len(val_ids), "test": len(test_ids),
                "ctrl_diag": len(ctrl_diag_ids),
            },
        },
        "per_system": per_system,
        "gpu_memory": {
            "per_system": gpu_peaks,
            "overall_peak_allocated_gb": round(max(v["peak_allocated_gb"] for v in gpu_peaks.values()), 3),
            "note": "per-system peaks are measured after reset_peak_memory_stats",
        },
        "timing_extrapolation": {
            "mean_step_time_s": round(mean_step, 4),
            "per_utterance_inference_s": round(per_utt_infer, 4),
            "assumptions": {
                "train_utterances_per_fold": TRAIN_UTTS_PER_FOLD,
                "test_utterances_per_fold": TEST_UTTS_PER_FOLD,
                "gradient_accumulation": 1,
                "note": ("linear extrapolation from a 12-step smoke; ignores warm-up, "
                         "dataloader overhead and early stopping"),
            },
            "per_fold_train_hours_one_system": round(per_fold_train_h, 3),
            "per_fold_inference_hours_all_systems": round(per_fold_infer_h, 3),
            "per_fold_all_systems_hours": round(per_fold_all_systems_h, 3),
            "full_15_fold_all_systems_hours": round(per_fold_all_systems_h * 15, 2),
            "full_15_fold_all_systems_gpu_days": round(per_fold_all_systems_h * 15 / 24, 2),
        },
        "assertions": assertions,
        "assertions_all_passed": all(a["passed"] for a in assertions),
        "metrics": recomputed["systems"],
        "recompute": {
            "source_file": Path(args.pred_out).name,
            "n_prediction_rows": len(predictions),
            "max_abs_diff_vs_inrun_macro_wer": max_diff,
            "status": "PASS" if max_diff < 1e-12 else "FAIL",
        },
        "wall_clock_s": round(time.time() - t_start, 1),
        "spec_correction": {
            "issue": ("SPEC v1.1 §6.3 instructed language=en / task=transcribe. v1.2 §6 "
                      "condensed the decode table and dropped the row, but never retracted "
                      "the instruction."),
            "found": ("transformers raises ValueError: cannot specify task or language "
                      "for an English-only model"),
            "resolution": ("generate() is called with neither language nor task for "
                           "whisper-small.en, keeping the checkpoint's own "
                           "forced_decoder_ids = [[1, 50362]] (<|notimestamps|>)"),
            "action": ("v1.2 §6 now states the correct call explicitly as a Gate B "
                       "finding; v1.1 stays SUPERSEDED"),
        },
    }

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(json.dumps({
        "report": args.report_out,
        "assertions": f"{sum(1 for a in assertions if a['passed'])}/{len(assertions)}",
        "all_passed": report["assertions_all_passed"],
        "failed": [a["assertion"] for a in assertions if not a["passed"]],
        "peak_gb": report["gpu_memory"]["overall_peak_allocated_gb"],
        "wall_clock_s": report["wall_clock_s"],
        "recompute": report["recompute"]["status"],
    }, indent=2))
    return 0 if report["assertions_all_passed"] else 1


def manifest_any_cohort(manifest, spk):
    for r in manifest.values():
        if r["spk_anon"] == spk:
            return r["cohort"]
    return "unknown"


def _macro_wer(pairs):
    rows = []
    for ref, hyp in pairs:
        rn, hn = M.dsr_normalize(ref), M.dsr_normalize(hyp)
        ew, nw = M.wer_counts(rn, hn)
        rows.append({"spk_anon": "diag", "edits_word": ew, "n_ref_words": nw})
    agg = M.aggregate_by_speaker(rows, "word")
    return M.macro_mean(M.speaker_rates(agg))


if __name__ == "__main__":
    raise SystemExit(main())
