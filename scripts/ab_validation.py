#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A/B the Phase 1 validation dedup against the pre-dedup implementation.

The "old" path below is a verbatim copy of ``val_loss`` + ``evaluate`` as they
stood at commit ``d80b004``: one mixed pass over every validation utterance, then
a second forward per control speaker. The "new" path is the production
``run_loso_exp001.evaluate_validation`` that replaced it.

Both run against the SAME model state, the SAME fold_00 validation ids (rebuilt
with the trainer's own rng sequence) and the SAME feature cache, so the comparison
is about the code path and nothing else. It reports the mixed-loss reassociation,
per-speaker loss deltas, macro-WER equality and hypothesis equality.

    # smoke on CPU, a handful of utterances per speaker
    CUDA_VISIBLE_DEVICES="" python scripts/ab_validation.py --ckpt <ckpt.pt> \
        --per-speaker 6 --device cpu --out <json>

    # authoritative run on the free GPU once fold_00 has finished
    CUDA_VISIBLE_DEVICES=1 python scripts/ab_validation.py --ckpt <ckpt.pt> \
        --out <json>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from transformers import WhisperProcessor  # noqa: E402

from src.audits.common import build_speaker_map, load_salt  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402
from src.eval.recompute import load_lexicon_words  # noqa: E402
from src.exp.gate_b_smoke import (build_audio_index, load_fold, load_manifest,  # noqa: E402
                                  make_model, pick)
from src.train.engine import control_diagnostics  # noqa: E402
from src.train.run_loso_exp001 import (FEATURE_CACHE_ENTRIES, build_labels,  # noqa: E402
                                       evaluate_validation, parse_config)


# ---------------------------------------------------------------------------
# The pre-dedup implementation, copied from d80b004 (do not "improve" it)
# ---------------------------------------------------------------------------
def old_evaluate(model, val_ids, manifest, ctl_spk, feats, labels_fn, device, wer_fn):
    def val_loss(ids):
        model.eval()
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(ids), 8):
                chunk = ids[i:i + 8]
                lab = labels_fn(chunk)
                out = model(input_features=torch.stack([feats(u) for u in chunk]).to(device),
                            labels=lab)
                n = int((lab != -100).sum())
                tot += float(out.loss.item()) * n
                ntok += n
        return tot / max(ntok, 1), ntok

    mixed, _ = val_loss(val_ids)
    per = {}
    for spk in ctl_spk:
        ids_spk = [u for u in val_ids if manifest[u]["spk_anon"] == spk]
        if not ids_spk:
            continue
        lost, ntok = val_loss(ids_spk)
        per[spk] = (wer_fn(ids_spk), len(ids_spk), lost, ntok)
    return {"loss": mixed, "per_speaker": per,
            "control_summary": control_diagnostics(per) if per else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validation dedup A/B")
    ap.add_argument("--config", default=str(
        REPO / "experiments/exp_001_baseline/gate_c/config_phase1.json"))
    ap.add_argument("--model-dir", default=os.environ.get("DSR_MODEL_DIR", ""),
                    help="whisper-small.en directory (or set DSR_MODEL_DIR)")
    ap.add_argument("--manifest", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"))
    ap.add_argument("--vocab", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz"))
    ap.add_argument("--folds", default=str(
        REPO / "experiments/exp_001_baseline/loso_15fold.csv"))
    ap.add_argument("--audio-root", action="append", default=None)
    ap.add_argument("--ckpt", required=True, help="ckpt.pt holding a trained model state")
    ap.add_argument("--system", default="B2", help="B1/B2 wrap the base model in LoRA")
    ap.add_argument("--fold", default="fold_00")
    ap.add_argument("--per-speaker", type=int, default=0, help="0 = every validation id")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tolerance", type=float, default=1e-5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    device = args.device
    # Host paths stay out of the repository: the two audio roots come from the same
    # environment variables run_phase1.sh uses.
    if args.audio_root:
        roots = list(args.audio_root)
    else:
        data_root = os.environ.get("DSR_DATA_ROOT", "")
        work_root = os.environ.get("DSR_WORK_DIR", "")
        roots = [str(Path(data_root) / "audio/noisereduce"),
                 str(Path(work_root) / "uasspeech_control_extracted/UASpeech/audio/noisereduce")]
    if not args.model_dir or not all(Path(r).is_dir() for r in roots):
        raise SystemExit("set DSR_MODEL_DIR / DSR_DATA_ROOT / DSR_WORK_DIR "
                         "(or pass --model-dir and --audio-root)")

    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if not str(k).startswith("_")}
    cfg = parse_config(raw)
    cfg.raw["model_dir"] = args.model_dir
    cfg.raw["_words"] = load_lexicon_words(args.vocab)

    manifest = load_manifest(args.manifest)
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = build_audio_index(roots, anon)
    proc = WhisperProcessor.from_pretrained(args.model_dir, local_files_only=True)
    tok = proc.tokenizer
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    # rebuild fold val_ids exactly as run_gpu() does: same rng seed, same order
    fold = load_fold(args.folds, args.fold)
    roles = fold["role"]
    train_spk = {s for s, r in roles.items() if r == "train"}
    val_spk = {s for s, r in roles.items() if r == "val"}
    test_spk = {s for s, r in roles.items() if r == "test"}
    cohort = {}
    for r in manifest.values():
        cohort.setdefault(r["spk_anon"], r["cohort"])
    train_ctrl = {s for s in train_spk if cohort.get(s) == "control"}

    rng = random.Random(int(cfg.raw["seed"]) + int(args.fold.split("_")[1]))
    pick(manifest, index, train_spk, rng, 10 ** 9, "train")
    pick(manifest, index, train_ctrl, rng, 10 ** 9, "train_ctl")
    val_ids = pick(manifest, index, val_spk, rng, 10 ** 9, "val")
    pick(manifest, index, test_spk, rng, 10 ** 9, "test")

    if args.per_speaker > 0:
        kept, seen = [], {}
        for u in val_ids:
            spk = manifest[u]["spk_anon"]
            if seen.get(spk, 0) < args.per_speaker:
                kept.append(u)
                seen[spk] = seen.get(spk, 0) + 1
        val_ids = kept

    ctl_spk = sorted({manifest[u]["spk_anon"] for u in val_ids
                      if manifest[u]["cohort"] == "control"})

    @lru_cache(maxsize=FEATURE_CACHE_ENTRIES)
    def feats(u):
        p = index[(manifest[u]["spk_anon"], manifest[u]["block"], manifest[u]["prompt_id"])]
        import soundfile as sf
        x, sr = sf.read(str(p), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    def labels_fn(ids):
        seqs = [build_labels(tok, manifest[u]["word"] or "", eot) for u in ids]
        mx = max(len(s) for s in seqs)
        lab = torch.full((len(seqs), mx), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        return lab.to(device)

    def infer(ids, constrain):
        out = []
        model.eval()
        for i in range(0, len(ids), 8):
            chunk = ids[i:i + 8]
            with torch.no_grad():
                seq = model.generate(torch.stack([feats(u) for u in chunk]).to(device),
                                     max_new_tokens=int(cfg.raw["max_new_tokens"]),
                                     num_beams=1, do_sample=False)
            out.extend(tok.batch_decode(seq, skip_special_tokens=True))
        return [o.strip() for o in out]

    def wer_factory(record):
        def wer_fn(ids):
            hyp = infer(ids, constrain=False)
            record.append((list(ids), hyp))
            rows = []
            for u, h in zip(ids, hyp):
                rn = M.dsr_normalize(manifest[u]["word"] or "")
                e, n = M.wer_counts(rn, M.dsr_normalize(h))
                rows.append({"spk_anon": manifest[u]["spk_anon"], "edits_word": e,
                             "n_ref_words": n})
            return M.macro_mean(M.speaker_rates(M.aggregate_by_speaker(rows, "word")))
        return wer_fn

    model, _ = make_model(args.model_dir, args.system)
    model = model.to(device)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    ckpt_step = int((payload.get("state") or {}).get("global_step", -1))

    rec_old, rec_new = [], []
    old = old_evaluate(model, val_ids, manifest, ctl_spk, feats, labels_fn, device,
                       wer_factory(rec_old))
    new = evaluate_validation(model, val_ids, manifest, frozenset(ctl_spk), feats,
                              labels_fn, device, wer_factory(rec_new))

    mixed_delta = abs(old["loss"] - new["loss"])
    per, ok = {}, mixed_delta <= args.tolerance
    for spk in sorted(old["per_speaker"]):
        o, n = old["per_speaker"][spk], new["per_speaker"].get(spk)
        if n is None:
            per[spk] = {"missing_in_new": True}
            ok = False
            continue
        loss_delta = abs(o[2] - n[2])
        per[spk] = {"wer_old": o[0], "wer_new": n[0], "wer_equal": o[0] == n[0],
                    "loss_old": o[2], "loss_new": n[2], "loss_abs_delta": loss_delta,
                    "n_utt_equal": o[1] == n[1], "n_tokens_equal": o[3] == n[3]}
        ok = ok and o[0] == n[0] and o[1] == n[1] and o[3] == n[3] and loss_delta <= args.tolerance

    hyps_equal = ([h for _, h in rec_old] == [h for _, h in rec_new]
                  and len(rec_old) == len(rec_new))
    ok = ok and hyps_equal and set(old["per_speaker"]) == set(new["per_speaker"])

    cs_old, cs_new = old.get("control_summary"), new.get("control_summary")
    cs_delta = (abs(cs_old["token_weighted_loss"] - cs_new["token_weighted_loss"])
                if cs_old and cs_new else None)
    ok = ok and cs_old is not None and cs_new is not None and cs_delta is not None

    report = {
        "schema_version": "1.0",
        "suite_name": "validation_dedup_ab",
        "purpose": "prove the C0-4 dedup changes no validation number",
        "device": str(device),
        "system": args.system,
        "fold": args.fold,
        "ckpt_global_step": ckpt_step,
        "n_val_utts": len(val_ids),
        "control_speakers": ctl_spk,
        "old_forwards": len(val_ids) + sum(len([u for u in val_ids
                                                if manifest[u]["spk_anon"] == s])
                                           for s in ctl_spk),
        "new_forwards": len(val_ids),
        "mixed_loss_old": old["loss"],
        "mixed_loss_new": new["loss"],
        "mixed_abs_delta": mixed_delta,
        "tolerance": args.tolerance,
        "control_summary_token_weighted_loss_delta": cs_delta,
        "hypotheses_identical": hyps_equal,
        "per_speaker": per,
        "all_equal_within_tolerance": ok,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("n_val_utts", "mixed_loss_old", "mixed_loss_new",
                       "mixed_abs_delta", "hypotheses_identical",
                       "all_equal_within_tolerance")}, indent=2))
    print(f"forwards: old={report['old_forwards']} new={report['new_forwards']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
