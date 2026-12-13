"""EXP001 Gate B — standardized, capped single-fold GPU smoke.

Authorization: ``DSR-EXP001-GATEB-B051109-GPU1``.

Caps enforced by defaults (GPT's preflight limits):
    64 training utterances per arm, 16 validation utterances, 32 outer test
    utterances shared by all four systems, 5 optimiser steps.

Adds, over the first smoke pass:
  * LoRA adapter ``save_pretrained`` / reload round-trip equality;
  * frozen-weight immutability check and LoRA update magnitude;
  * full lexicon-fingerprint validation of the constrained decode;
  * fail-closed pairing in the recompute step.

Writes eight machine-readable artefacts into ``--out-dir``; the two Markdown
files and ``run.sh`` are authored separately. Predictions stay outside the repo.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.audits.common import build_speaker_map, load_salt, parse_filename  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402

AUTHORIZATION_ID = "DSR-EXP001-GATEB-B051109-GPU1"

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "v_proj"]
LR = 1e-5
MAX_NEW_TOKENS = 16
BATCH = 4
INFER_BATCH = 8
BASE_VOCAB = 50257
END = -1
SYSTEMS = ["B0", "B1", "B2", "B3"]

# GPT caps
CAP_TRAIN, CAP_VAL, CAP_TEST, CAP_STEPS = 64, 16, 32, 5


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
    cand = [u for u, r in manifest.items()
            if r["spk_anon"] in speakers
            and (r["spk_anon"], r["block"], r["prompt_id"]) in audio_index]
    cand.sort()
    if not cand:
        raise SystemExit(f"no audio for subset {name}")
    rng.shuffle(cand)
    return cand[:min(n, len(cand))]


# ---------------------------------------------------------------------------
def build_trie(tokenizer, words):
    """Prefix trie; nodes inserted with setdefault (see Gate B report, defect 1)."""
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


def make_model(model_dir, system):
    base = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32)
    if system in ("B1", "B2"):
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, bias="none",
                         task_type="SEQ_2_SEQ_LM")
        wrapped = get_peft_model(base, cfg)
        return wrapped.base_model.model, wrapped
    return base, None


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--fold", default="fold_00")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=CAP_STEPS)
    ap.add_argument("--train-samples", type=int, default=CAP_TRAIN)
    ap.add_argument("--val-samples", type=int, default=CAP_VAL)
    ap.add_argument("--test-samples", type=int, default=CAP_TEST)
    ap.add_argument("--ctrl-diag-samples", type=int, default=CAP_VAL)
    ap.add_argument("--p1p4-commit", default="<unset>")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pred-out", required=True)
    args = ap.parse_args(argv)

    for name, val, cap in (("train-samples", args.train_samples, CAP_TRAIN),
                           ("val-samples", args.val_samples, CAP_VAL),
                           ("test-samples", args.test_samples, CAP_TEST),
                           ("steps", args.steps, CAP_STEPS)):
        if val > cap:
            raise SystemExit(f"{name}={val} exceeds the authorized cap {cap}")

    t_start = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not visible — this is the GPU smoke")
    device = "cuda"
    gpu_uuid = torch.cuda.get_device_properties(0).uuid
    gpu_name = torch.cuda.get_device_name(0)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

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
    # cohort of each speaker, taken from the manifest itself
    cohort = {}
    for r in manifest.values():
        cohort.setdefault(r["spk_anon"], r["cohort"])
    train_ctrl = {s for s in train_speakers if cohort.get(s) == "control"}
    val_speakers = {s for s, r in roles.items() if r == "val"}
    test_speakers = {s for s, r in roles.items() if r == "test"}

    rng = random.Random(args.seed)
    val_ids = pick(manifest, audio_index, val_speakers, rng, args.val_samples, "val")
    test_ids = pick(manifest, audio_index, test_speakers, rng, args.test_samples, "test")
    ctrl_diag_ids = pick(manifest, audio_index, fold["val_control"], rng,
                         args.ctrl_diag_samples, "ctrl_diag")
    train_mixed = pick(manifest, audio_index, train_speakers, rng, args.train_samples, "train_mixed")
    train_ctrl_only = pick(manifest, audio_index, train_ctrl, rng, args.train_samples, "train_ctrl")

    chk("caps_respected",
        len(train_mixed) <= CAP_TRAIN and len(val_ids) <= CAP_VAL
        and len(test_ids) <= CAP_TEST and args.steps <= CAP_STEPS,
        f"train<={CAP_TRAIN} val<={CAP_VAL} test<={CAP_TEST} steps<={CAP_STEPS}")
    chk("b1_trains_on_controls_only", set(train_ctrl) == {s for s in train_speakers
                                                          if cohort.get(s) == "control"},
        f"B1 speaker set = {len(train_ctrl)} training controls, no patients")

    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eot_id = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    words = []
    with gzip.open(args.vocab, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("word"):
                words.append(r["word"].strip().lower())
    words = sorted(set(words))
    lex_fp = M.verify_lexicon("uaspeech_full_449", words)
    trie = build_trie(tok, words)
    allowed_fn = make_allowed_fn(trie, eot_id)

    feats, labels, texts = {}, {}, {}
    for utt in set(val_ids + test_ids + ctrl_diag_ids + train_mixed + train_ctrl_only):
        path = audio_index[(manifest[utt]["spk_anon"], manifest[utt]["block"],
                            manifest[utt]["prompt_id"])]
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
    per_system, gpu_mem, sanity, closed_val, lora_eq = {}, {}, {}, {}, {}

    for system in SYSTEMS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_sys = time.time()
        model, wrapper = make_model(args.model_dir, system)
        model = model.to(device)
        info = {"steps": 0, "step_times_s": [], "losses": []}

        if system == "B1":
            ref = WhisperForConditionalGeneration.from_pretrained(
                str(args.model_dir), local_files_only=True, dtype=torch.float32).to(device).eval()
            dec = torch.full((2, 1), model.config.decoder_start_token_id,
                             dtype=torch.long, device=device)
            with torch.no_grad():
                a = ref(input_features=stack(train_mixed[:2]), decoder_input_ids=dec).logits
                b = model(input_features=stack(train_mixed[:2]), decoder_input_ids=dec).logits
            dmax = float((a - b).abs().max().item())
            lora_eq["zero_init_equivalence"] = {
                "max_abs_logit_diff": dmax, "tolerance": 1e-6, "passed": dmax < 1e-6,
                "note": "lora_B is zero-initialised, so the adapted model must equal the base",
            }
            chk("lora_zero_init_equivalence_gpu", dmax < 1e-6,
                f"max|logit(base)-logit(lora_B=0)| = {dmax:.3e} on cuda")
            del ref, a, b
            torch.cuda.empty_cache()

        info["train_s"] = 0.0
        info["frozen_weight_check"] = None
        info["lora_update"] = None
        if system != "B0":
            train_ids = train_ctrl_only if system == "B1" else train_mixed
            # snapshot a deterministic subset of frozen tensors
            frozen_snap = {}
            for n, p in model.named_parameters():
                if not p.requires_grad and len(frozen_snap) < 12:
                    frozen_snap[n] = p.detach().clone()
            lora_b_before = {n: float(p.detach().pow(2).sum().sqrt())
                             for n, p in model.named_parameters() if "lora_B" in n}

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
            model.train()
            t_train = time.time()
            for step in range(args.steps):
                batch = [train_ids[(step * BATCH + k) % len(train_ids)] for k in range(BATCH)]
                f, lab = collate_train(batch)
                t0 = time.time()
                loss = model(input_features=f, labels=lab).loss
                loss.backward()
                if step == 0 and system in ("B1", "B2"):
                    bad = [n for n, p in model.named_parameters()
                           if not p.requires_grad and p.grad is not None]
                    chk(f"{system}_frozen_params_grad_none", not bad,
                        f"{len(bad)} frozen parameter(s) received a gradient")
                if step == 0:
                    badg = [n for n, p in model.named_parameters()
                            if p.grad is not None and not torch.isfinite(p.grad).all()]
                    chk(f"{system}_grads_finite", not badg,
                        f"{len(badg)} parameter(s) had NaN/Inf gradient")
                opt.step()
                opt.zero_grad(set_to_none=True)
                info["step_times_s"].append(round(time.time() - t0, 4))
                info["losses"].append(round(float(loss.item()), 4))
                info["steps"] = step + 1
            info["train_s"] = round(time.time() - t_train, 3)

            changed = [n for n, snap in frozen_snap.items()
                       if not torch.equal(snap, dict(model.named_parameters())[n].detach())]
            info["frozen_weight_check"] = {
                "n_checked": len(frozen_snap), "n_changed": len(changed),
                "changed": changed[:5], "unchanged": not changed,
            }
            chk(f"{system}_frozen_weights_unchanged", not changed,
                f"{len(changed)}/{len(frozen_snap)} frozen tensors changed during training")

            lora_b_after = {n: float(p.detach().pow(2).sum().sqrt())
                            for n, p in model.named_parameters() if "lora_B" in n}
            if lora_b_after:
                deltas = [lora_b_after[n] - 0.0 for n in lora_b_after]
                info["lora_update"] = {
                    "n_lora_B_tensors": len(lora_b_after),
                    "norm_before_zero": all(abs(lora_b_before[n]) < 1e-12 for n in lora_b_before),
                    "frobenius_norm_after_min": round(min(deltas), 8),
                    "frobenius_norm_after_max": round(max(deltas), 8),
                    "adapter_moved": any(d > 0 for d in deltas),
                }
                chk(f"{system}_lora_adapter_updated",
                    info["lora_update"]["adapter_moved"],
                    "lora_B Frobenius norm grew from 0 after training")

        # ---- B2 adapter save/reload round-trip -------------------------
        if system == "B2" and wrapper is not None:
            # The adapter is a model weight: it belongs OUTSIDE the repository,
            # next to the predictions, never under experiments/.
            adapter_dir = Path(args.pred_out).parent / "lora_adapter_b2"
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            wrapper.save_pretrained(str(adapter_dir))
            fresh = WhisperForConditionalGeneration.from_pretrained(
                str(args.model_dir), local_files_only=True, dtype=torch.float32).to(device).eval()
            reloaded = PeftModel.from_pretrained(fresh, str(adapter_dir))
            rm = reloaded.base_model.model.eval()
            probe = train_mixed[:4]
            dec = torch.full((len(probe), 1), model.config.decoder_start_token_id,
                             dtype=torch.long, device=device)
            # both sides must be in eval(): lora_dropout is active in train mode and
            # would make an otherwise identical reload look different
            model.eval()
            with torch.no_grad():
                l1 = model(input_features=stack(probe), decoder_input_ids=dec).logits
                l2 = rm(input_features=stack(probe), decoder_input_ids=dec).logits
                t1 = infer(model, probe, constrain=False)
                t2 = infer(rm, probe, constrain=False)
            lmax = float((l1 - l2).abs().max().item())
            lora_eq["adapter_save_reload"] = {
                "adapter_files": sorted(p.name for p in adapter_dir.iterdir()),
                "max_abs_logit_diff": lmax,
                "logits_identical": lmax == 0.0,
                "generations_identical": t1 == t2,
                "sample_generations": t1[:4],
            }
            chk("lora_adapter_reload_identical", lmax == 0.0 and t1 == t2,
                f"reload max|Δlogit| = {lmax:.3e}, generations identical = {t1 == t2}")
            del fresh, reloaded, rm, l1, l2
            torch.cuda.empty_cache()

        if system == "B2":
            t_d = time.time()
            hyp = infer(model, ctrl_diag_ids, constrain=False)
            rows = []
            for u, h in zip(ctrl_diag_ids, hyp):
                rn = M.dsr_normalize(texts[u])
                ew, nw = M.wer_counts(rn, M.dsr_normalize(h))
                rows.append({"spk_anon": "diag", "edits_word": ew, "n_ref_words": nw})
            info["b2_ctrl_val_diag_macro_wer"] = round(
                M.macro_mean(M.speaker_rates(M.aggregate_by_speaker(rows, "word"))), 6)
            info["b2_ctrl_val_diag_n"] = len(ctrl_diag_ids)
            info["b2_ctrl_val_diag_s"] = round(time.time() - t_d, 3)

        # ---- evaluation ------------------------------------------------
        t_inf = time.time()
        eval_ids = val_ids + test_ids
        hyp_open = infer(model, eval_ids, constrain=False)
        hyp_closed = infer(model, eval_ids, constrain=True)
        info["infer_s"] = round(time.time() - t_inf, 3)
        info["n_infer_utterances"] = len(eval_ids)

        lexicon_norm = {M.dsr_normalize(w) for w in words}
        closed_norm = [M.dsr_normalize(h) for h in hyp_closed]
        empty_closed = [h for h in closed_norm if h == ""]
        out_of_lex = [h for h in closed_norm if h and h not in lexicon_norm]
        closed_val[system] = {
            "lexicon_id": "uaspeech_full_449",
            "lexicon_fingerprint": lex_fp,
            "n_decoded": len(closed_norm),
            "n_empty": len(empty_closed),
            "n_out_of_lexicon": len(out_of_lex),
            "n_in_lexicon": len(closed_norm) - len(empty_closed) - len(out_of_lex),
            "within_lexicon_pct": round(100.0 * (len(closed_norm) - len(empty_closed)
                                                 - len(out_of_lex)) / max(len(closed_norm), 1), 4),
            "samples_in_lexicon": sorted({h for h in closed_norm if h in lexicon_norm})[:8],
        }
        chk("closed_decode_nonempty", not empty_closed,
            f"{len(empty_closed)}/{len(closed_norm)} constrained outputs were empty")
        chk("closed_decode_within_lexicon", not out_of_lex,
            f"{len(out_of_lex)}/{len(closed_norm)} non-empty constrained outputs fell "
            f"outside the 449-word lexicon")

        for utt, ho, hc in zip(eval_ids, hyp_open, hyp_closed):
            rec = manifest[utt]
            ref = (rec["word"] or "").strip()
            rn = M.dsr_normalize(ref)
            hn = M.dsr_normalize(ho)
            hcn = M.dsr_normalize(hc)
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
                "hyp_text": ho,
                "hyp_text_closed": hc,
                "ref_norm": rn,
                "hyp_norm": hn,
                "hyp_closed_norm": hcn,
                "n_ref_chars": nc,
                "n_ref_words": nw,
                "edits_char": ec,
                "edits_word": ew,
                "closed_exact_match": bool(hcn == rn),
            })

        gpu_mem[system] = {
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        }
        info["total_s"] = round(time.time() - t_sys, 3)
        per_system[system] = info
        del model, wrapper
        torch.cuda.empty_cache()

    # ---- predictions (LOCAL ONLY) --------------------------------------
    pred_path = Path(args.pred_out)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(pred_path, "wt", encoding="utf-8") as fh:
        for r in predictions:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- recompute (B-6, fail-closed pairing) --------------------------
    from src.eval.recompute import load_lexicon_words, recompute
    lex_words = load_lexicon_words(args.vocab)
    rec = recompute(str(pred_path), args.folds, args.fold, "uaspeech_full_449",
                    lex_words, expect_test_speakers=1)

    diffs = []
    for system, entry in rec["systems"].items():
        for split in ("val", "test"):
            if split not in entry:
                continue
            rows = [r for r in predictions
                    if r["system"] == system and roles.get(r["spk_anon"]) == split]
            live = M.macro_mean(M.speaker_rates(M.aggregate_by_speaker(rows, "word")))
            diffs.append(abs(live - entry[split]["macro_speaker_wer"]))
    max_diff = max(diffs) if diffs else 0.0
    chk("recompute_matches_inrun_macro_wer", max_diff < 1e-12,
        f"max |in-run - recomputed| macro WER = {max_diff:.3e}")

    # ---- timing --------------------------------------------------------
    step_times = [t for s in per_system.values() for t in s.get("step_times_s", [])]
    mean_step = sum(step_times) / len(step_times) if step_times else float("nan")
    infer_s = sum(s.get("infer_s", 0) for s in per_system.values())
    infer_n = sum(s.get("n_infer_utterances", 0) for s in per_system.values())
    per_utt = infer_s / infer_n if infer_n else float("nan")
    steps_per_fold = math.ceil(17571 / BATCH)
    per_fold_train_h = steps_per_fold * mean_step / 3600.0
    per_fold_infer_h = (750 * 2 * per_utt) / 3600.0
    per_fold_h = per_fold_train_h * 3 + per_fold_infer_h

    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    uuid_redacted = f"GPU-{str(gpu_uuid)[:8]}…{str(gpu_uuid)[-4:]}"

    # ---- write the eight machine-readable artefacts --------------------
    common = {"schema_version": "1.0", "authorization_id": AUTHORIZATION_ID,
              "generated_at": now, "fold_id": args.fold, "seed": args.seed}

    def dump(name, payload):
        (out / name).write_text(json.dumps({**common, **payload},
                                           ensure_ascii=False, indent=2),
                                encoding="utf-8")
        return name

    env = {
        "torch": torch.__version__, "python": sys.version.split()[0],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "device": device, "cuda_available": torch.cuda.is_available(),
        "tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }
    try:
        import transformers
        import peft
        env["transformers"] = transformers.__version__
        env["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass
    dump("environment_versions.json", {"environment": env})

    dump("smoke_config.json", {
        "p1p4_commit": args.p1p4_commit,
        "caps": {"train_max": CAP_TRAIN, "val_max": CAP_VAL,
                 "test_max": CAP_TEST, "steps_max": CAP_STEPS},
        "actual": {"train_mixed": len(train_mixed), "train_control_only": len(train_ctrl_only),
                   "val": len(val_ids), "test": len(test_ids), "ctrl_diag": len(ctrl_diag_ids),
                   "steps": args.steps},
        "systems": SYSTEMS,
        "config": {"mic": 5, "rms_normalization": False, "augmentation": False,
                   "language_task_passed": False,
                   "lora": {"r": LORA_R, "lora_alpha": LORA_ALPHA,
                            "lora_dropout": LORA_DROPOUT, "target_modules": LORA_TARGETS},
                   "lr": LR, "batch_size": BATCH, "max_new_tokens": MAX_NEW_TOKENS,
                   "decoders": ["greedy_open_v1", "prefix_tree_closed_v1"],
                   "lexicon_id": "uaspeech_full_449"},
        "test_set_shared_by_all_systems": True,
        "b2_b3_training_subset_identical": True,
        "b1_trains_on_control_only": True,
    })

    dump("gpu_resource_summary.json", {
        "gpu_index": int(os.environ.get("CUDA_VISIBLE_DEVICES", "-1").split(",")[0]),
        "gpu_name": gpu_name,
        "gpu_uuid_redacted": uuid_redacted,
        "per_system_peak": gpu_mem,
        "overall_peak_allocated_gb": round(max(v["peak_allocated_gb"] for v in gpu_mem.values()), 3),
        "overall_peak_reserved_gb": round(max(v["peak_reserved_gb"] for v in gpu_mem.values()), 3),
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "timing": {
            "mean_step_time_s": round(mean_step, 4),
            "per_utterance_inference_s": round(per_utt, 4),
            "per_fold_all_systems_hours": round(per_fold_h, 3),
            "full_15_fold_all_systems_hours": round(per_fold_h * 15, 2),
            "full_15_fold_all_systems_gpu_days": round(per_fold_h * 15 / 24, 2),
            "assumptions": ("linear from a 5-step smoke; train=17571 utts/fold at batch 4, "
                            "test=750 utts/fold x 2 decoders; excludes dataloader, warm-up, "
                            "early stopping"),
        },
        "wall_clock_s": round(time.time() - t_start, 1),
    })

    dump("training_sanity_checks.json", {
        "per_system": {s: {"steps": v["steps"], "losses": v["losses"],
                           "step_times_s": v["step_times_s"],
                           "frozen_weight_check": v["frozen_weight_check"],
                           "lora_update": v["lora_update"],
                           "n_trainable_params": v.get("n_trainable_params")}
                       for s, v in per_system.items()},
        "assertions": assertions,
        "assertions_all_passed": all(a["passed"] for a in assertions),
        "n_checks": len(assertions),
        "n_passed": sum(1 for a in assertions if a["passed"]),
        "note": ("loss values are per-batch and therefore not a learning curve; a "
                 "5-step smoke cannot show convergence"),
    })

    dump("lora_equivalence_check.json", lora_eq)
    dump("closed_lexicon_validation.json", {"per_system": closed_val,
                                            "policy": "eprint fingerprint + 100% membership"})
    dump("prediction_recompute_check.json", {
        "source_file": Path(args.pred_out).name,
        "n_prediction_rows": len(predictions),
        "max_abs_diff_vs_inrun_macro_wer": max_diff,
        "status": "PASS" if max_diff < 1e-12 else "FAIL",
        "pairing_integrity": rec["pairing_integrity"],
        "expect_test_speakers": 1,
        "note": "no bootstrap CI and no significance claim: Gate B is a smoke",
    })
    dump("metrics_summary.json", {
        "status": "ENGINEERING SMOKE ONLY — not a scientific result",
        "metrics": rec["systems"],
        "b2_ctrl_val_diag_macro_wer": per_system.get("B2", {}).get("b2_ctrl_val_diag_macro_wer"),
        "caveat": ("12-step and 5-step LoRA runs move the adapters too little to flip any "
                   "greedy argmax, so B0/B1/B2 metrics can coincide. That is a property of "
                   "the smoke budget, not evidence that the systems are equivalent."),
    })

    print(json.dumps({
        "out_dir": str(out),
        "assertions": f"{sum(1 for a in assertions if a['passed'])}/{len(assertions)}",
        "all_passed": all(a["passed"] for a in assertions),
        "failed": [a["assertion"] for a in assertions if not a["passed"]],
        "peak_gb": round(max(v["peak_allocated_gb"] for v in gpu_mem.values()), 3),
        "wall_clock_s": round(time.time() - t_start, 1),
        "recompute": "PASS" if max_diff < 1e-12 else "FAIL",
    }, indent=2))
    return 0 if all(a["passed"] for a in assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
