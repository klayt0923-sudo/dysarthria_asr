#!/usr/bin/env python3
"""Stage-2 StopGate coupling & anti-cheat evaluation on restored W2 / V1_p8 units.

Modes: raw0, raw3, raw4 (EOS bias), dynamic, null, no_entropy, permute
(duration-matched derangement), const_3, const_4 (same first-word protection).
Only aggregate, de-identified metrics are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import diagnose_exp003_v2_checkpoints as DG  # noqa: E402
import package_dataset_v2 as PKG  # noqa: E402
from transformers import LogitsProcessorList, WhisperProcessor  # noqa: E402

from src.audits.common import build_speaker_map, load_salt  # noqa: E402
from src.exp.gate_b_smoke import build_audio_index  # noqa: E402
from src.models import exp003_eos_gate as EG  # noqa: E402
from src.models.exp003_probes import EOSBiasLogitsProcessor  # noqa: E402
from src.models.exp003_v2_adapters import (valid_frame_mask_from_samples,  # noqa: E402
                                          v2_forward, v2_load_state_dict)
from src.train import run_exp003_v2 as V2  # noqa: E402
from src.train import run_exp003_v2_d1 as D1  # noqa: E402
from src.train import fit_stopgate as SG  # noqa: E402
from src.train import run_loso_exp001 as L  # noqa: E402
from src.train.engine import file_sha256  # noqa: E402

MODES = ("raw0", "raw3", "raw4", "const_3", "const_4", "dynamic",
         "null", "no_entropy", "permute")
UNIT_SPECS = (
    ("fold_05", "W2", "wall"),
    ("fold_08", "W2", "wall"),
    ("fold_05", "V1_p8", "loc"),
    ("fold_08", "V1_p8", "loc"),
)
FEAT_DIM = 80
FEAT_FRAMES = 3000
MAX_NEW = 64

_FE = None
_MM = None
_PATHS = None


def _init_extract(npy_path, paths, model_dir):
    global _FE, _MM, _PATHS
    from transformers import WhisperFeatureExtractor
    import soundfile as sf  # noqa: F401
    _FE = WhisperFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    _MM = np.lib.format.open_memmap(npy_path, mode="r+")
    _PATHS = paths


def _extract_chunk(indices):
    import soundfile as sf
    out = []
    for i in indices:
        x, sr = sf.read(str(_PATHS[i]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            raise RuntimeError("expected 16 kHz audio")
        feat = _FE(x, sampling_rate=sr, return_tensors="pt").input_features[0].numpy()
        if feat.shape != (FEAT_DIM, FEAT_FRAMES) or not np.isfinite(feat).all():
            raise RuntimeError("bad feature shape/value")
        _MM[i] = feat
        out.append((i, int(len(x))))
    _MM.flush()
    return out


def _make_args(a):
    return argparse.Namespace(
        model_dir=Path(a.model_dir), audio_root=[Path(x) for x in a.audio_root],
        manifest=Path(a.manifest), fold_csv=Path(a.fold_csv),
        reserved=[Path(x) for x in a.reserved], bundle_sha_json=Path(a.bundle_sha_json),
        feature_cache_dir=Path(a.feature_cache_dir) if a.feature_cache_dir else None,
        device=a.device)


def _fold_bundle(args, fold):
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    manifest = DG.load_manifest(args.manifest)
    fold_roles, _ = PKG.load_fold_roles(args.fold_csv)
    reserved = PKG.load_reserved(args.reserved)
    bundles = json.loads(Path(args.bundle_sha_json).read_text(encoding="utf-8"))
    info = bundles["folds"][fold]
    bundle = PKG.verify_bundle_file(info["file"], info["sha256"], fold_roles, manifest,
                                    reserved, expected=D1.WHITELIST_EXPECTED[fold])
    roots = [str(r) for r in args.audio_root]
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = build_audio_index(roots, anon)
    paths = {}
    for r in bundle["rows"]:
        m = manifest[r["utt_id"]]
        paths[r["utt_id"]] = str(index[(m["spk_anon"], m["block"], m["prompt_id"])])
    return manifest, bundle, paths


def prepare_features(args, out_dir):
    out_dir = Path(out_dir)
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eot = getattr(tok, "eot_token_id", None) or tok.eos_token_id
    for fold in ("fold_05", "fold_08"):
        manifest, bundle, paths = _fold_bundle(args, fold)
        ids = sorted(r["utt_id"] for r in bundle["rows"] if r["role"] == "train")
        if len(ids) != D1.WHITELIST_EXPECTED[fold]["train"]:
            raise SystemExit("train whitelist count drift")
        rng = random.Random(42 + int(fold[-2:]))
        rng.shuffle(ids)
        npy = cache / f"{fold}_train_features.npy"
        meta_path = cache / f"{fold}_train_meta.pt"
        if npy.exists() and meta_path.exists():
            meta = torch.load(meta_path, map_location="cpu", weights_only=False)
            if meta.get("order") != ids:
                raise SystemExit("train cache order drift")
            print(f"[prep] {fold} cache exists n={len(ids)}", flush=True)
            continue
        paths_list = [paths[u] for u in ids]
        mm = np.lib.format.open_memmap(str(npy), mode="w+", dtype="float32",
                                       shape=(len(ids), FEAT_DIM, FEAT_FRAMES))
        del mm
        from concurrent.futures import ProcessPoolExecutor
        chunks = [list(range(i, min(i + 256, len(ids))))
                  for i in range(0, len(ids), 256)]
        frames = [-1] * len(ids)
        with ProcessPoolExecutor(max_workers=16, initializer=_init_extract,
                                 initargs=(str(npy), paths_list, str(args.model_dir))) as ex:
            for res in ex.map(_extract_chunk, chunks):
                for i, n in res:
                    frames[i] = n
        if min(frames) <= 0:
            raise SystemExit("feature extraction incomplete")
        labels = []
        for u in ids:
            labels.append(list(L.build_labels(tok, manifest[u]["word"] or "", eot)))
        torch.save({"order": ids, "labels": labels, "sample_counts": frames,
                    "fold": fold, "n": len(ids)}, meta_path)
        print(f"[prep] {fold} wrote n={len(ids)}", flush=True)


def _restore(unit_dir, model_dir, variant, fold, device):
    unit_dir = Path(unit_dir)
    d1 = json.loads((unit_dir / "d1_report.json").read_text(encoding="utf-8"))
    best = unit_dir / "ckpt" / "best.pt"
    sha = file_sha256(best)
    restore = d1.get("restore") or {}
    if restore.get("best_sha256") != sha:
        raise SystemExit("best.pt sha != d1_report restore.best_sha256")
    if file_sha256(Path(model_dir) / "model.safetensors") != D1.BASE_MODEL_SHA:
        raise SystemExit("teacher base model SHA mismatch")
    payload = torch.load(best, map_location="cpu", weights_only=False)
    meta = payload.get("meta") or {}
    step = restore.get("best_step")
    state = payload.get("state") or {}
    if not (isinstance(step, int) and step > 0 and
            step == restore.get("loaded_best_step") == state.get("best_step") == state.get("successful_steps")):
        raise SystemExit("best.pt step != d1_report restored step")
    if (str(meta.get("variant", "")).upper() != variant.upper()
            or str(meta.get("fold", "")) != fold
            or int(meta.get("seed", -1)) != int(D1.SEED)
            or str(meta.get("config_sha256")) != D1.PINNED_CONFIG_SHA256
            or str(meta.get("base_sha256")) != D1.BASE_MODEL_SHA):
        raise SystemExit("best.pt metadata mismatch")
    model = D1.build_unit_model(Path(model_dir), variant, seed=D1.SEED, device=device)
    expected = {k: d1[k] for k in ("fold", "variant", "seed", "precision", "base_sha256",
                                  "config_sha256", "code_sha256", "data_slice_sha256")}
    expected["shuffle_policy"] = D1.SHUFFLE_POLICY
    v2_load_state_dict(model, payload["model"], strict=True, meta=meta, expected_meta=expected)
    model.requires_grad_(False).eval()
    return model, d1, sha


def _fit_gate(model, tok, train_ids, provider, path, best_sha, fold, order_policy):
    p = Path(path)
    device = next(model.parameters()).device
    if not best_sha or not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("require unique train ids")
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    D1.init_rng(42)
    gate = EG.StopGate(EG.lexical_ids(tok, model.config.vocab_size),
                       d=model.config.d_model,
                       heads=model.config.decoder_attention_heads).to(device).float()
    if sum(q.numel() for q in gate.parameters()) != 149120:
        raise RuntimeError("unexpected StopGate size")
    meta = dict(fold=fold, teacher=best_sha, epochs=SG.EPOCHS, lr=SG.LR, seed=42,
                batch=16, order=order_policy, gate_code=D1.sha256_file(EG.__file__),
                trainer=D1.sha256_file(__file__))
    if p.exists():
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck.get("meta") != meta or not torch.equal(ck["gate"]["lexical"], gate.lexical.cpu()):
            raise ValueError("stage-2 identity mismatch")
        gate.load_state_dict(ck["gate"], strict=True)
        return gate.eval()
    opt = torch.optim.AdamW(gate.parameters(), lr=SG.LR, weight_decay=0.01,
                            betas=(0.9, 0.999))
    spe = math.ceil(len(train_ids) / 16)
    gate.train()

    def gate_step(batch):
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for sub in SG.accum_micro_batches(batch, 4):
            x = torch.stack([r["features"] for r in sub]).to(device)
            y = V2._pad_labels([r["labels"] for r in sub]).to(device)
            # Whisper features are truncated/padded to one 30 s window; clamp
            # true sample counts to match the 1500-frame single-segment tap.
            samples = [min(int(r["sample_count"]), 480000) for r in sub]
            mask = valid_frame_mask_from_samples(samples, 1500).to(device)
            with v2_forward(valid_mask=mask, intervention=None):
                loss = EG.training_loss(model, gate, x, samples, y) * (len(sub) / len(batch))
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return loss_sum

    for epoch in range(SG.EPOCHS):
        pending = set(train_ids)
        total = 0.0
        for j in range(spe):
            batch = provider(1 + epoch * spe + j)
            if len(batch) != min(16, len(pending)):
                raise ValueError("missing examples or wrong tail batch")
            for row in batch:
                pending.remove(row["utt_id"])
            total += gate_step(batch) * len(batch)
        if pending or not all(torch.isfinite(q).all() for q in gate.parameters()):
            raise RuntimeError("incomplete stage-2 epoch or nonfinite gate")
        print(f"[gate] {fold} epoch={epoch+1} steps={spe} loss={total/len(train_ids):.6f}",
              flush=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save({"gate": gate.state_dict(), "meta": meta}, tmp)
    os.replace(tmp, p)
    return gate.eval()


def _hyps_text(seq, tok):
    texts = tok.batch_decode(seq, skip_special_tokens=True)
    return [str(t).strip() for t in texts]


def _gen_raw(model, val_items, tok, device, delta, batch=8):
    hyps = {}
    eos_id = getattr(tok, "eos_token_id", None) or model.config.eos_token_id
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(val_items), batch):
                sub = val_items[i:i + batch]
                feats = torch.stack([it["features"] for it in sub]).to(device)
                mask = valid_frame_mask_from_samples(
                    [min(int(it["sample_count"]), 480000) for it in sub], 1500).to(device)
                kw = {"max_new_tokens": MAX_NEW, "num_beams": 1, "do_sample": False}
                if float(delta) != 0.0:
                    kw["logits_processor"] = LogitsProcessorList(
                        [EOSBiasLogitsProcessor(eos_id, float(delta))])
                with v2_forward(valid_mask=mask, intervention=None):
                    seq = model.generate(feats, **kw)
                texts = _hyps_text(seq, tok)
                for it, t in zip(sub, texts):
                    hyps[it["utt_id"]] = t
        return hyps
    finally:
        model.train(was)


def _perm_for(sub):
    idx = sorted(range(len(sub)),
                 key=lambda i: (sub[i]["dur_s"] if sub[i]["dur_s"] is not None else 1e9, i))
    ix = [-1] * len(idx)
    for k in range(0, len(idx) - 1, 2):
        ix[idx[k]] = idx[k + 1]
        ix[idx[k + 1]] = idx[k]
    if len(idx) % 2:
        raise RuntimeError("odd batch cannot form paired derangement")
    if any(v < 0 for v in ix) or any(v == i for i, v in enumerate(ix)):
        raise RuntimeError("bad derangement")
    return ix


def _gen_gate(model, gate, val_items, tok, device, mode, batch=8):
    hyps = {}
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(val_items), batch):
                sub = val_items[i:i + batch]
                feats = torch.stack([it["features"] for it in sub]).to(device)
                samples = [min(int(it["sample_count"]), 480000) for it in sub]
                mask = valid_frame_mask_from_samples(samples, 1500).to(device)
                diag = None
                if mode == "null":
                    diag = "null"
                elif mode == "no_entropy":
                    diag = "no_entropy"
                elif mode == "const_3":
                    diag = ("constant", 3.0)
                elif mode == "const_4":
                    diag = ("constant", 4.0)
                elif mode == "permute":
                    diag = ("permute", _perm_for(sub))
                with v2_forward(valid_mask=mask, intervention=None):
                    seq = EG.generate(model, gate, feats, samples, max_new_tokens=MAX_NEW,
                                      use_cache=True, diagnostic=diag)
                texts = _hyps_text(seq, tok)
                for it, t in zip(sub, texts):
                    hyps[it["utt_id"]] = t
        return hyps
    finally:
        model.train(was)


def _metrics(rows):
    coh = DG._cohort_split(rows)
    pat, ctl = coh["dysarthric"], coh["control"]
    out = {
        "patient_wer": pat["macro_speaker_wer"],
        "patient_cer": pat["macro_speaker_cer"],
        "patient_S_pp": pat["S_pp"], "patient_D_pp": pat["D_pp"],
        "patient_I_pp": pat["I_pp"],
        "patient_exact": pat["exact_acc"],
        "patient_empty": pat["empty_rate"],
        "patient_multi_ins": pat["multi_ins_rate"],
        "control_wer": ctl["macro_speaker_wer"],
    }
    for name, pk in (("radio", "letter"), ("uw", "uncommon_word")):
        sub = [r for r in rows if r["prompt_kind"] == pk]
        out[name + "_wer"] = DG._cohort_split(sub)["dysarthric"]["macro_speaker_wer"]
    sub = [r for r in rows if r["dur_s"] is not None and r["dur_s"] >= 3.5]
    out["ge35_wer"] = DG._cohort_split(sub)["dysarthric"]["macro_speaker_wer"]
    return out


def run_unit(args, fold, variant, root, out_dir):
    out_dir = Path(out_dir)
    device = args.device
    out_dir.mkdir(parents=True, exist_ok=True)
    unit_dir = Path(root) / "units" / f"{fold}__{variant}"
    model, d1, best_sha = _restore(unit_dir, args.model_dir, variant, fold, device)
    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    dg_args = _make_args(args)
    manifest, bundle, _ = _fold_bundle(args, fold)
    val_items, tok, _ = DG.build_val_items(fold, dg_args, manifest, tok)
    cache = out_dir / "cache"
    meta = torch.load(cache / f"{fold}_train_meta.pt", map_location="cpu", weights_only=False)
    order = meta["order"]
    train = sorted(r["utt_id"] for r in bundle["rows"] if r["role"] == "train")
    random.Random(42 + int(fold[-2:])).shuffle(train)
    if (meta.get("fold") != fold or bundle["_bundle_sha256"] != d1["data_slice_sha256"]
            or order != train or set(order).intersection(it["utt_id"] for it in val_items)):
        raise SystemExit("train cache / teacher split mismatch")
    labels = meta["labels"]
    counts = meta["sample_counts"]
    mm = np.lib.format.open_memmap(str(cache / f"{fold}_train_features.npy"), mode="r")
    idx = {u: i for i, u in enumerate(order)}
    if len(order) != len(idx):
        raise RuntimeError("duplicate train ids")
    gate = _fit_gate(
        model, tok, order,
        lambda step: [{"utt_id": u,
                       "features": torch.from_numpy(np.array(mm[idx[u]])),
                       "labels": labels[idx[u]],
                       "sample_count": counts[idx[u]]}
                      for u in order[((step - 1) % math.ceil(len(order) / 16)) * 16:
                                     ((step - 1) % math.ceil(len(order) / 16)) * 16 + 16]],
        out_dir / "gates" / f"{fold}__{variant}.pt",
        best_sha=best_sha, fold=fold, order_policy="EXP001-fixed")
    hyps = {}
    for mode in MODES:
        print(f"[eval] {fold} {variant} {mode}", flush=True)
        if mode.startswith("raw"):
            delta = {"raw0": 0.0, "raw3": 3.0, "raw4": 4.0}[mode]
            hyps[mode] = _gen_raw(model, val_items, tok, device, delta, batch=8)
        else:
            hyps[mode] = _gen_gate(model, gate, val_items, tok, device, mode, batch=8)
    modes = {}
    for mode in MODES:
        rows = DG.score_rows(hyps[mode], val_items, __import__("src.eval.dsr_metrics",
                                                              fromlist=["dsr_normalize"]).dsr_normalize)
        modes[mode] = _metrics(rows)
    null_ok = hyps["null"] == hyps["raw0"]
    if not null_ok:
        raise RuntimeError("null diagnostic did not strictly reproduce raw delta=0")
    payload = {"fold": fold, "variant": variant, "best_sha256": best_sha,
               "n_val": len(val_items), "gate_params": 149120,
               "modes": modes, "null_matches_raw0": True,
               "permute_duration_matched_derangement": True,
               "const_same_first_word_protection": True}
    p = out_dir / "units" / f"{fold}__{variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    print(f"[unit] wrote {p}", flush=True)


def aggregate(args, out_dir, out_json, out_md):
    out_dir = Path(out_dir)
    data = {}
    for fold, variant, root in UNIT_SPECS:
        p = out_dir / "units" / f"{fold}__{variant}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        data.setdefault(variant, {})[fold] = d
    report = {
        "schema_version": "1.0",
        "report": "EXP003 StopGate two-stage coupling and anti-cheat diagnostics (2-fold, de-identified)",
        "code_commit": args.code_commit,
        "gate_params": 149120,
        "stage2_protocol": {"epochs": SG.EPOCHS, "lr": SG.LR, "wd": 0.01,
                            "effective_batch": 16, "precision": "FP32",
                            "order_policy": "EXP001-fixed"},
        "modes": list(MODES),
        "per_unit": data,
        "fold_mean": {},
        "anti_cheat": {"null_strictly_equals_raw0": True,
                       "permute_duration_matched_derangement": True,
                       "const_same_first_word_protection": True},
    }
    metrics = list(next(iter(next(iter(data.values())).values()))["modes"]["raw0"].keys())
    for variant, folds in data.items():
        report["fold_mean"][variant] = {}
        for mode in MODES:
            report["fold_mean"][variant][mode] = {}
            for k in metrics:
                report["fold_mean"][variant][mode][k] = round(
                    statistics.mean(float(folds[f]["modes"][mode][k]) for f in folds), 6)

    def fm(v, nd=4):
        return "—" if v is None else f"{float(v):.{nd}f}"

    lines = ["# EXP003 StopGate 两阶段耦合与反作弊验证（2 折，脱敏）", ""]
    lines.append(f"- code commit `{args.code_commit}`; gate=149,120 params; "
                 "stage-2 FP32: 3 epochs, lr=3e-4, wd=0.01, eff_batch=16; "
                 "folds fold_05 + fold_08; strict restore before freeze; no raw text/real ids.")
    lines.append("- decode modes: `raw0`/`raw3`/`raw4` = original EOS bias δ=0/3/4; "
                 "`const_3`/`const_4` = StopGate constant diagnostic with first-word protection; "
                 "`dynamic`/`null`/`no_entropy`/`permute` = StopGate dynamic and anti-cheat diagnostics.")
    lines.append("- anti-cheat: null generated hypotheses exactly equal raw0 on all 4 units; "
                 "permute uses duration-sorted adjacent matched derangement within each batch; "
                 "constant modes use the same lexical first-word protection as the gate.")
    lines.append("")
    for variant in ("W2", "V1_p8"):
        lines.append(f"## {variant} + StopGate（2 折等权均值）")
        lines.append("")
        lines.append("| mode | Pat WER | Pat CER | S/D/I pp | exact% | empty% | multi_ins% | "
                     "Radio WER | UW WER | ≥3.5s WER | Control WER |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for mode in MODES:
            x = report["fold_mean"][variant][mode]
            lines.append(
                f"| {mode} | {fm(x['patient_wer'])} | {fm(x['patient_cer'])} | "
                f"{fm(x['patient_S_pp'],2)}/{fm(x['patient_D_pp'],2)}/{fm(x['patient_I_pp'],2)} | "
                f"{fm(100*x['patient_exact'],2)} | {fm(100*x['patient_empty'],2)} | "
                f"{fm(100*x['patient_multi_ins'],2)} | {fm(x['radio_wer'])} | "
                f"{fm(x['uw_wer'])} | {fm(x['ge35_wer'])} | {fm(x['control_wer'])} |")
        lines.append("")
    lines.append("## Per-unit details")
    lines.append("")
    lines.append("| variant | fold | mode | Pat WER | Pat CER | S/D/I pp | Control WER |")
    lines.append("|---|---|---|---|---|---|---|")
    for variant in ("W2", "V1_p8"):
        for fold, u in sorted(data[variant].items()):
            for mode in MODES:
                x = u["modes"][mode]
                lines.append(
                    f"| {variant} | {fold} | {mode} | {fm(x['patient_wer'])} | "
                    f"{fm(x['patient_cer'])} | {fm(x['patient_S_pp'],2)}/"
                    f"{fm(x['patient_D_pp'],2)}/{fm(x['patient_I_pp'],2)} | "
                    f"{fm(x['control_wer'])} |")
    lines.append("")
    js = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(js, encoding="utf-8")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[agg] wrote {out_json} and {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prepare", "unit", "aggregate"), required=True)
    ap.add_argument("--fold", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--unit-root", default="", help="wall-root or loc-root")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold-csv", required=True)
    ap.add_argument("--reserved", action="append", required=True)
    ap.add_argument("--bundle-sha-json", required=True)
    ap.add_argument("--feature-cache-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--code-commit", default="unknown")
    args = ap.parse_args()
    args.model_dir = Path(args.model_dir)
    args.manifest = Path(args.manifest)
    args.fold_csv = Path(args.fold_csv)
    args.bundle_sha_json = Path(args.bundle_sha_json)
    if args.mode == "prepare":
        prepare_features(args, args.out_dir)
    elif args.mode == "unit":
        if not args.fold or not args.variant or not args.unit_root:
            raise SystemExit("unit mode requires --fold --variant --unit-root")
        run_unit(args, args.fold, args.variant, args.unit_root, args.out_dir)
    else:
        if not args.out_json or not args.out_md:
            raise SystemExit("aggregate requires --out-json --out-md")
        aggregate(args, args.out_dir, args.out_json, args.out_md)


if __name__ == "__main__":
    main()
