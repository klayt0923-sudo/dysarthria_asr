#!/usr/bin/env python3
"""Relay A: read-only Table 1 (V1 + Ours/W2) 15-fold EOS sensitivity.

For every completed Table 1 checkpoint (30 units) restore best.pt, run the same
single-segment greedy open decoding on the held-out fold test speaker, and report:

  delta0   : original unbiased decoding, exact-hypothesis verification against
             the frozen extra_seed42.jsonl.gz predictions (main Table 1 unchanged)
  const_3  : EOS +3.0 only after the first lexical token (same first-word
             protection as StopGate const_3), sensitivity diagnostic
  delta_3  : raw EOS +3.0 at every decode step

No EOS calibration is applied to the main delta=0 table.  No external LM, no
closed lexicon and no test/Block-2 access.  Reports contain de-identified
aggregate metrics only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList, WhisperProcessor

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import diagnose_exp003_v2_checkpoints as DG  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402
from src.models import exp003_eos_gate as EG  # noqa: E402
from src.models.exp003_probes import EOSBiasLogitsProcessor  # noqa: E402
from src.train import run_exp003_v2_d1 as D  # noqa: E402

CONDITIONS = ("delta0", "const_3", "delta_3")
SYSTEMS = ("V1", "Ours")
VARIANT = {"V1": "V1", "Ours": "W2"}
FOLDS = tuple(f"fold_{i:02d}" for i in range(15))


class FirstWordProtectedEOSBias(LogitsProcessor):
    """Add delta to EOS only after at least one generated lexical token."""

    def __init__(self, eos_id: int, delta: float, lexical: torch.Tensor):
        self.eos = int(eos_id)
        self.delta = float(delta)
        self.lexical = lexical.to(dtype=torch.bool).cpu()
        self.prefix = None
        self._cache = {}

    def __call__(self, input_ids, scores):
        if self.prefix is None:
            self.prefix = int(input_ids.size(1))
        dev = input_ids.device
        lex = self._cache.get(dev)
        if lex is None:
            lex = self.lexical.to(dev)
            self._cache[dev] = lex
        seen = lex[input_ids[:, self.prefix:]].any(dim=-1)
        out = scores.clone()
        old = scores[:, self.eos]
        out[:, self.eos] = torch.where(seen & torch.isfinite(old),
                                       old + self.delta, old)
        return out


def _read_hyps(path: Path):
    by = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r["hyp_norm"] != M.dsr_normalize(r["hyp_text"])
                    or M.wer_counts(r["ref_norm"], r["hyp_norm"]) != (r["edits_word"], r["n_ref_words"])
                    or M.cer_counts(r["ref_norm"], r["hyp_norm"]) != (r["edits_char"], r["n_ref_chars"])):
                raise ValueError("inconsistent frozen open prediction")
            by[(r["fold_id"], r["system"])][r["utt_id"]] = r["hyp_text"]
    return by


def _test_items(manifest, test_ids):
    items = []
    for u in test_ids:
        m = manifest[u]
        items.append({
            "utt_id": u, "speaker": m["spk_anon"], "severity": m["severity_band"],
            "cohort": m["cohort"], "prompt_kind": m["prompt_kind"],
            "dur_s": m["dur_s"], "word_text": m["word"],
        })
    return items


def _features(items, paths, proc):
    import soundfile as sf
    feats = {}
    for it in items:
        x, sr = sf.read(str(paths[it["utt_id"]]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000 or len(x) == 0:
            raise RuntimeError("unexpected 16 kHz WAV length/sample rate")
        feats[it["utt_id"]] = proc.feature_extractor(
            x, sampling_rate=sr, return_tensors="pt").input_features[0]
    return feats


@torch.no_grad()
def _generate(model, items, feats, tok, proc, condition, eos_id, lexical, device):
    model.eval()
    hyps = {}
    for i in range(0, len(items), 8):
        sub = items[i:i + 8]
        x = torch.stack([feats[it["utt_id"]] for it in sub]).to(device)
        kw = {"max_new_tokens": 64, "num_beams": 1, "do_sample": False}
        if condition == "const_3":
            kw["logits_processor"] = LogitsProcessorList(
                [FirstWordProtectedEOSBias(eos_id, 3.0, lexical)])
        elif condition == "delta_3":
            kw["logits_processor"] = LogitsProcessorList(
                [EOSBiasLogitsProcessor(eos_id, 3.0)])
        seq = model.generate(x, **kw)
        texts = tok.batch_decode(seq, skip_special_tokens=True)
        for it, text in zip(sub, texts, strict=True):
            hyps[it["utt_id"]] = str(text).strip()
    return hyps


def _load_best(model, ckpt_dir, state_entry):
    best = Path(ckpt_dir) / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    from src.train import run_table1_extra as X
    if X.file_sha256(best) != state_entry["best_sha256"]:
        raise ValueError("best.pt SHA256 mismatch")
    payload = torch.load(best, map_location="cpu", weights_only=True)
    st = payload.get("state") or {}
    if int(st.get("best_step", -1)) != int(state_entry["best_step"]):
        raise ValueError("best.pt step != state.json best_step")
    if st.get("global_step") != state_entry["best_step"]:
        raise ValueError("best.pt is not the selected step")
    X._check_full_pissa(model, payload["model"], "")
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return str(best)


def _metric_entry(hyps, items):
    rows = DG.score_rows(hyps, items, M.dsr_normalize)
    if len({r["spk"] for r in rows}) != 1 or any(r["cohort"] != "dysarthric" for r in rows):
        raise ValueError("expected one patient per test fold")
    pat = DG._basic(rows)
    return {
        "patient_macro_wer": sum(r["word_edits"] for r in rows) / pat["ref_words"],
        "patient_macro_cer": sum(r["char_edits"] for r in rows) / pat["ref_chars"],
        "patient_S_pp": pat["S_pp"], "patient_D_pp": pat["D_pp"],
        "patient_I_pp": pat["I_pp"],
        "patient_exact": pat["exact_acc"],
        "patient_empty": pat["empty_rate"],
        "patient_multi_ins": pat["multi_ins_rate"],
        "patient_ins_any": pat["ins_any_rate"],
        "n_utterances": pat["n_utterances"],
        "ref_words": pat["ref_words"],
    }


def _mean_entry(vals):
    out = {"n_folds": len(vals)}
    for k in ("patient_macro_wer", "patient_macro_cer", "patient_exact",
              "patient_empty", "patient_multi_ins", "patient_ins_any"):
        xs = [v[k] for v in vals if v.get(k) is not None]
        out[k] = (M.macro_mean(dict(enumerate(xs))) if k in ("patient_macro_wer", "patient_macro_cer")
                  else round(statistics.mean(xs), 6))
    for k in ("patient_S_pp", "patient_D_pp", "patient_I_pp"):
        xs = [v[k] for v in vals if v.get(k) is not None]
        out[k] = round(statistics.mean(xs), 4) if xs else None
    return out


def main(argv=None):
    from src.train import run_table1_extra as X
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra-root", type=Path, required=True,
                    help="Table 1 extra output dir (state.json, checkpoints, extra_seed42.jsonl.gz)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path, action="append", required=True)
    ap.add_argument("--manifest", type=Path, default=X.DATA / "dsr_manifest.csv.gz")
    ap.add_argument("--vocab", type=Path, default=X.DATA / "dsr_vocab_freq.csv.gz")
    ap.add_argument("--report-dir", type=Path,
                    default=X.EXP / "reports")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    raw, digest = X.L.load_pinned_config()
    cfg = X.L.parse_config(raw)
    a.old_preds = a.extra_root / "extra_seed42.jsonl.gz"
    manifest, paths, plans, words, audio_id = X.inputs(a, cfg)
    root = a.extra_root.resolve()
    state_path = root / "state.json"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    completed = state.get("completed") or {}
    missing = [f"{f}|{s}|42" for f in FOLDS for s in SYSTEMS
               if f"{f}|{s}|42" not in completed]
    if missing:
        raise SystemExit(f"Table 1 incomplete: {len(missing)} units missing: {missing[:4]}")
    pred_path = root / "extra_seed42.jsonl.gz"
    if not pred_path.is_file():
        raise FileNotFoundError(pred_path)
    X.check_archive(pred_path, SYSTEMS, plans, manifest)
    hyps_pred = _read_hyps(pred_path)
    ckpts = {}
    for f in FOLDS:
        for system in SYSTEMS:
            key = f"{f}|{system}|42"
            ck = root / "checkpoints" / f / system
            best = ck / "best.pt"
            if not best.is_file():
                raise FileNotFoundError(best)
            if (f, system) not in hyps_pred:
                raise RuntimeError(f"missing frozen predictions for {f}/{system}")
            entry = completed[key]
            if (entry.get("variant") != VARIANT[system] or entry.get("gated") is not False
                    or entry.get("loaded_best_step") != entry["best_step"]):
                raise ValueError(f"not a verified ungated unit: {key}")
            if a.check_only and X.file_sha256(best) != entry["best_sha256"]:
                raise ValueError(f"best.pt SHA256 mismatch: {key}")
            ckpts[(f, system)] = (ck, entry)
    if a.check_only:
        print(json.dumps({
            "status": "CHECK_ONLY_PASS", "units": len(ckpts),
            "extra_root": str(root), "folds": list(FOLDS),
            "conditions": list(CONDITIONS), "config_sha256": digest,
            "audio_id": audio_id,
        }, ensure_ascii=False, indent=2))
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("real EOS sensitivity evaluation requires CUDA")
    proc = WhisperProcessor.from_pretrained(str(a.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eos_id = getattr(tok, "eos_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    lexical = None
    units = []
    for f in FOLDS:
        test_ids = plans[f][2]
        items = _test_items(manifest, test_ids)
        feats = _features(items, paths, proc)
        for system in SYSTEMS:
            variant = VARIANT[system]
            ck, entry = ckpts[(f, system)]
            model = D.build_unit_model(a.model_dir, variant, seed=42, device=a.device)
            if lexical is None:
                # Tokenizer.vocab_size can exclude Whisper's added IDs.
                lexical = EG.lexical_ids(tok, model.config.vocab_size)
            _load_best(model, ck, entry)
            unit = {"fold": f, "system": system, "variant": variant,
                    "n_utterances": len(items), "conditions": {}}
            for cond in CONDITIONS:
                hyps = _generate(model, items, feats, tok, proc, cond,
                                 eos_id, lexical, a.device)
                if cond == "delta0":
                    frozen = hyps_pred[(f, system)]
                    mism = sum(1 for it in items
                               if hyps.get(it["utt_id"], "") != frozen.get(it["utt_id"]))
                    unit["delta0_exact_mismatch"] = int(mism)
                    if mism:
                        raise RuntimeError(f"delta0 mismatch {f}/{system}: {mism}")
                unit["conditions"][cond] = _metric_entry(hyps, items)
            units.append(unit)
            print(f"[eos-relay] {f} {system} delta0_mismatch=0 "
                  f"wer={unit['conditions']['delta0']['patient_macro_wer']:.6f} "
                  f"const3={unit['conditions']['const_3']['patient_macro_wer']:.6f} "
                  f"delta3={unit['conditions']['delta_3']['patient_macro_wer']:.6f}",
                  flush=True)
    by = {}
    for system in SYSTEMS:
        by[system] = {}
        for cond in CONDITIONS:
            vals = [u["conditions"][cond] for u in units if u["system"] == system]
            by[system][cond] = _mean_entry(vals)
        by[system]["per_fold"] = {
            f: {cond: next(u["conditions"][cond] for u in units
                           if u["fold"] == f and u["system"] == system)
                for cond in CONDITIONS}
            for f in FOLDS}
    report = {
        "schema_version": 1,
        "report": "Table 1 EOS sensitivity (V1 + Ours/W2, 15-fold, de-identified)",
        "protocol": "EXP001 full-block 15-fold LOSO test speakers; same delta=0 main table",
        "conditions": list(CONDITIONS),
        "condition_note": "const_3 = EOS +3.0 only after first lexical token; "
                          "delta_3 = raw EOS +3.0 at every step; "
                          "delta0 main table is unchanged",
        "model_id": "openai/whisper-small.en",
        "config_sha256": digest,
        "seed": 42,
        "folds": list(FOLDS),
        "systems": list(SYSTEMS),
        "units": sorted(units, key=lambda u: (u["fold"], u["system"])),
        "summary": by,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = a.report_dir
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "table1_eos_sensitivity.json"
    mp = out / "table1_eos_sensitivity.md"
    if jp.is_symlink() or mp.is_symlink():
        raise ValueError("refusing linked report paths")
    D._atomic_json(jp, report)
    L = ["# Table 1 EOS sensitivity (V1 + Ours/W2, 15-fold, de-identified)\n",
         "\n- delta=0 is verified against frozen extra_seed42 predictions and is NOT modified.",
         "\n- `const_3` protects the first generated word (EOS +3 after first lexical token); "
         "`delta_3` is raw EOS +3 at every step. Sensitivity only.\n",
         "\n## 15-fold summary (patient macro)\n",
         "| system | condition | WER | CER | S/D/I pp | exact% | empty% | multi_ins% |",
         "|---|---|---|---|---|---|---|---|"]
    for system in SYSTEMS:
        for cond in CONDITIONS:
            e = by[system][cond]
            L.append(f"| {system} | {cond} | {e['patient_macro_wer']:.6f} | "
                     f"{e['patient_macro_cer']:.6f} | "
                     f"{e['patient_S_pp']:.2f}/{e['patient_D_pp']:.2f}/{e['patient_I_pp']:.2f} | "
                     f"{100*e['patient_exact']:.2f} | {100*e['patient_empty']:.2f} | "
                     f"{100*e['patient_multi_ins']:.2f} |")
    L += ["\n## Per-fold patient macro WER/CER\n",
          "| fold | system | delta0 WER/CER | const_3 WER/CER | delta_3 WER/CER |",
          "|---|---|---|---|---|"]
    for f in FOLDS:
        for system in SYSTEMS:
            pf = by[system]["per_fold"][f]
            cells = [f"{pf[c]['patient_macro_wer']:.6f}/{pf[c]['patient_macro_cer']:.6f}"
                     for c in CONDITIONS]
            L.append(f"| {f} | {system} | " + " | ".join(cells) + " |")
    D._atomic_text(mp, "\n".join(L) + "\n")
    print(f"[eos-relay] COMPLETE units={len(units)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
