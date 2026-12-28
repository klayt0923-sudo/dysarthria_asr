#!/usr/bin/env python3
"""Relay C: Table 2B independent Block-2 holdout (B1+B3 training, no Table 1 weights).

Protocol:
  * train only on dysarthric B1+B3 plus either control B1+B3 (D13+C13) or all
    control blocks B1+B2+B3 (D13+C123, aligned with DyPCL);
  * never load any Table 1 / EXP003 full-block checkpoint or weight;
  * test only the independent Block-2 of the 15 dysarthric speakers, split into
    CTEST (155 canonical prompts) and TEST (all 255 Block-2 prompts), separately;
  * report patient macro WER/CER, S/D/I, exact/empty/multi_ins, four severity
    bands, under open greedy and closed prefix-tree decoding; no external LM;
  * raw transcripts and real speaker ids are never written to reports.

`--check-only` is pure CPU and validates all counts, prompt subsets and the
zero-leakage invariant (patient Block-2 test utterances disjoint from train/val;
control Block-2 absent from D13+C13 training; CTEST ⊆ TEST; no control in CTEST).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.audits import common  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402
from src.eval.recompute import load_lexicon_words  # noqa: E402
from src.models import exp003_wallbreakers as WB  # noqa: E402
from src.train import run_exp003_v2_d1 as D  # noqa: E402
from src.train import run_loso_exp001 as L  # noqa: E402
from src.train.engine import Engine  # noqa: E402

FEATURE_CACHE_ENTRIES = 512

DATA = REPO / "experiments/exp_000_data_audit"
BASE = REPO / "experiments/exp_001_baseline"
CONFIGS = ("D13+C13", "D13+C123")
VARIANTS = ("V1", "W2")
BANDS = {"mild": "H", "moderate": "M", "severe": "L", "profound": "VL"}
SEVERITIES = tuple(BANDS)


def load_manifest(path: Path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "5" not in r["mics"].split():
                continue
            r = dict(r)
            r["dur_s"] = float(r["dur_s"]) if r.get("dur_s") not in (None, "") else None
            if r["utt_id"] in rows:
                raise ValueError("duplicate M5 utterance")
            rows[r["utt_id"]] = r
    return rows


def load_csv(path: Path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_protocol(manifest_path: Path, split_path: Path, ctest_path: Path,
                   canonical_path: Path):
    man = load_manifest(manifest_path)
    if len(man) != 21381:
        raise ValueError(f"M5 manifest size {len(man)} != 21381")
    speakers = {r["spk_anon"] for r in man.values()}
    cohorts = {r["cohort"] for r in man.values()}
    if len(speakers) != 28 or cohorts != {"control", "dysarthric"}:
        raise ValueError("unexpected speaker/cohort set")
    if len({(r["spk_anon"], r["block"], r["prompt_id"]) for r in man.values()}) != len(man):
        raise ValueError("duplicate (speaker, block, prompt) keys")
    roles = {}
    role_rows = load_csv(split_path)
    for r in role_rows:
        roles[(r["spk_anon"], r["block"])] = r
    ctest_rows = load_csv(ctest_path)
    ctest = {(r["spk_anon"], r["block"]): r for r in ctest_rows}
    if not (len(roles) == len(role_rows) == len(ctest) == len(ctest_rows) == 84):
        raise ValueError("duplicate or missing split row")
    can = json.loads(canonical_path.read_text(encoding="utf-8"))
    canon = set(can["prompt_ids"])
    if len(canon) != 155 or can.get("lexicon_id") != "uaspeech_canonical_155":
        raise ValueError("bad canonical 155 prompt file")
    # Every role cell must exist for all 28 speakers x 3 blocks and match the manifest.
    for spk in sorted(speakers):
        for block in ("B1", "B2", "B3"):
            if (spk, block) not in roles or (spk, block) not in ctest:
                raise ValueError(f"missing protocol row {block}")
            r = roles[(spk, block)]
            if r["cohort"] != spkcohort(man, spk) or ctest[(spk, block)]["cohort"] != r["cohort"]:
                raise ValueError("speaker cohort drift")
            exp_role = "test" if (block == "B2") else "train"
            if r["role"] != exp_role:
                raise ValueError("unexpected block role")
            # CTEST protocol has zero control test rows: only patient B2 is test.
            exp_ctest_split = "test" if (block == "B2" and r["cohort"] == "dysarthric") else "train"
            if ctest[(spk, block)]["split"] != exp_ctest_split:
                raise ValueError("ctest split disagrees with split role")
            n_m5 = sum(1 for m in man.values() if m["spk_anon"] == spk and m["block"] == block)
            if n_m5 != int(r["n_utts_eval_mic5"]):
                raise ValueError("manifest/protocol M5 count mismatch")
            if block == "B2":
                if int(ctest[(spk, block)]["n_utts_test_canonical_155_eval_mic5"]) > 0:
                    if spkcohort(man, spk) != "dysarthric":
                        raise ValueError("control leaked into CTEST protocol")
    # Build row sets by protocol role, block and cohort.
    def rows_for(block, cohort):
        return sorted(u for u, r in man.items()
                      if r["block"] == block and r["cohort"] == cohort)
    pat_b1 = rows_for("B1", "dysarthric")
    pat_b3 = rows_for("B3", "dysarthric")
    pat_b2 = rows_for("B2", "dysarthric")
    ctl_b1 = rows_for("B1", "control")
    ctl_b2 = rows_for("B2", "control")
    ctl_b3 = rows_for("B3", "control")
    train_c13 = sorted(pat_b1 + pat_b3 + ctl_b1 + ctl_b3)
    train_c123 = sorted(train_c13 + ctl_b2)
    test_ids = pat_b2
    test_set = set(test_ids)
    ctest_ids = sorted(u for u in test_ids if man[u]["prompt_id"] in canon)
    if (len(train_c13), len(train_c123), len(test_ids), len(ctest_ids)) != (14245,17560,3821,2321):
        raise ValueError("Block-2 M5 counts drift")
    if set(ctest_ids) != {u for u in test_ids if man[u]["prompt_kind"] != "uncommon_word"}:
        raise ValueError("canonical-155 IDs disagree with TEST minus UW")
    per_ctest = Counter(man[u]["spk_anon"] for u in ctest_ids)
    if any(per_ctest[sp] != int(ctest[sp, "B2"]["n_utts_test_canonical_155_eval_mic5"])
           for sp in speakers):
        raise ValueError("CTEST per-speaker drift")
    groups = {(man[u]["spk_anon"], man[u]["severity_band"]) for u in test_ids}
    if Counter(s for _, s in groups) != {"mild":5, "moderate":3, "severe":3, "profound":4}:
        raise ValueError("unexpected severity grouping")
    # zero-leakage / subset invariants
    if set(test_ids) & set(train_c13):
        raise ValueError("patient Block-2 test leaked into D13+C13 train")
    if set(test_ids) & set(train_c123):
        raise ValueError("patient Block-2 test leaked into D13+C123 train")
    if set(ctl_b2) & set(train_c13):
        raise ValueError("control Block-2 in D13+C13 train")
    if not set(ctl_b2) <= set(train_c123):
        raise ValueError("control Block-2 missing from D13+C123 train")
    if not set(ctest_ids) <= test_set:
        raise ValueError("CTEST not subset of TEST")
    if any(man[u]["cohort"] != "dysarthric" or man[u]["block"] != "B2"
           for u in test_ids):
        raise ValueError("non-patient-B2 test row")
    if any(man[u]["cohort"] != "dysarthric" for u in ctest_ids):
        raise ValueError("control in CTEST")
    # deterministic 10% validation split of each training pool
    def split_val(train, cfg):
        rng = random.Random(42)
        ids = list(train)
        rng.shuffle(ids)
        n_val = max(1, int(round(0.10 * len(ids))))
        val = sorted(ids[:n_val])
        tr = sorted(ids[n_val:])
        if set(val) & set(test_ids) or set(tr) & set(test_ids):
            raise ValueError("validation leakage")
        return tr, val
    pools = {}
    for combo, train in (("D13+C13", train_c13), ("D13+C123", train_c123)):
        tr, va = split_val(train, combo)
        pools[combo] = {"train": tr, "val": va}
    return {
        "manifest": man, "speakers": sorted(speakers), "canon": canon,
        "pools": pools, "test_ids": test_ids, "ctest_ids": ctest_ids,
        "counts": {
            "train_D13_C13": len(pools["D13+C13"]["train"]),
            "val_D13_C13": len(pools["D13+C13"]["val"]),
            "train_D13_C123": len(pools["D13+C123"]["train"]),
            "val_D13_C123": len(pools["D13+C123"]["val"]),
            "test": len(test_ids), "ctest": len(ctest_ids),
            "test_total": len(test_ids), "ctest_total": len(ctest_ids),
        },
    }


def spkcohort(man, spk):
    vals = {r["cohort"] for r in man.values() if r["spk_anon"] == spk}
    if len(vals) != 1:
        raise ValueError("mixed cohort per speaker")
    return next(iter(vals))


def audio_paths(manifest, audio_roots, model_dir):
    speakers = set()
    for root in audio_roots:
        p = Path(root)
        if not p.is_dir():
            raise FileNotFoundError(p)
        speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    from src.exp import gate_b_smoke as GB  # lazy: needs soundfile only on real runs
    anon = common.build_speaker_map(speakers, common.load_salt(create=False))
    index = GB.build_audio_index([str(x) for x in audio_roots], anon)
    paths = {}
    missing = []
    for u, r in manifest.items():
        key = (r["spk_anon"], r["block"], r["prompt_id"])
        if key not in index:
            missing.append(u)
        else:
            paths[u] = index[key]
    if missing:
        raise RuntimeError(f"missing audio for {len(missing)} rows")
    return paths


# Local copies keep this relay independent of scripts/ at import time and ensure
# no raw transcript ever enters reports.
DG_align_counts = D._align_counts_sdi


def DG_char_edits(ref, hyp):
    return M.cer_counts(ref, hyp)[0]


def DG_has_repeat3(words):
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run >= 3:
            return True
    return False


def _metrics(rows):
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
        b[0] += r["S"] + r["D"] + r["I"]
        b[1] += r["ref_words"]
        b[2] += r["char_edits"]
        b[3] += r["ref_chars"]
    spk_cohort = {r["spk"]: r["cohort"] for r in rows}
    pat = [spk_cohort[k] == "dysarthric" for k in by_spk]
    wer = {k: v[0] / max(1, v[1]) for k, v in by_spk.items()}
    cer = {k: v[2] / max(1, v[3]) for k, v in by_spk.items()}
    pw = [wer[k] for k in by_spk if spk_cohort[k] == "dysarthric"]
    pc = [cer[k] for k in by_spk if spk_cohort[k] == "dysarthric"]
    cw = [wer[k] for k in by_spk if spk_cohort[k] == "control"]
    cc = [cer[k] for k in by_spk if spk_cohort[k] == "control"]
    return {
        "n_utterances": n, "n_speakers": len(by_spk),
        "ref_words": rw, "ref_chars": rc,
        "S": S, "D": D, "I": I,
        "S_pp": round(100 * S / max(1, rw), 4),
        "D_pp": round(100 * D / max(1, rw), 4),
        "I_pp": round(100 * I / max(1, rw), 4),
        "wer_pooled": round((S + D + I) / max(1, rw), 6),
        "cer_pooled": round(ce / max(1, rc), 6),
        "patient_macro_wer": round(sum(pw) / len(pw), 6) if pw else None,
        "patient_macro_cer": round(sum(pc) / len(pc), 6) if pc else None,
        "control_macro_wer": round(sum(cw) / len(cw), 6) if cw else None,
        "control_macro_cer": round(sum(cc) / len(cc), 6) if cc else None,
        "exact_acc": round(sum(1 for r in rows if r["exact"]) / n, 6),
        "empty_rate": round(sum(1 for r in rows if r["empty"]) / n, 6),
        "multi_ins_rate": round(sum(1 for r in rows if r["multi_ins"]) / n, 6),
    }


def _rows_with_align(hyps, ids, manifest, subset, normalizer):
    rows = []
    for u in ids:
        ref = normalizer(manifest[u]["word"] or "")
        hyp = normalizer(hyps[u])
        S, D, I = DG_align_counts(ref.split(), hyp.split())
        rows.append({
            "spk": manifest[u]["spk_anon"], "cohort": manifest[u]["cohort"],
            "severity": manifest[u]["severity_band"], "prompt_kind": manifest[u]["prompt_kind"],
            "ref_words": len(ref.split()), "hyp_words": len(hyp.split()),
            "ref_chars": len(ref.replace(" ", "")), "char_edits": DG_char_edits(ref, hyp),
            "S": S, "D": D, "I": I, "exact": (S + D + I) == 0,
            "empty": len(hyp.split()) == 0, "ins_any": I >= 1,
            "multi_ins": I >= 2, "repeat3": DG_has_repeat3(hyp.split()),
        })
    return rows


def _report_metrics(rows):
    out = {"overall": _metrics(rows), "per_severity": {}, "subsets": {}}
    groups = {}
    for sev, band in BANDS.items():
        sub = [r for r in rows if r["severity"] == sev]
        m = out["per_severity"][sev] = _metrics(sub)
        m["intelligibility"] = band
        if sub:
            sp = defaultdict(lambda: [0, 0])
            for r in sub:
                sp[r["spk"]][0] += r["S"] + r["D"] + r["I"]
                sp[r["spk"]][1] += r["ref_words"]
            groups[band] = (len(sp), (m["S"]+m["D"]+m["I"]) / m["ref_words"],
                            sum(e / n for e, n in sp.values()) / len(sp))
    # DyPCL Table 1 and Table 4 differ. Keep both intra-group conventions explicit.
    if len(groups) == 4:
        out["group_wer"] = {}
        for i, name in ((1, "pooled_within_band"), (2, "speaker_macro_within_band")):
            out["group_wer"][name] = {
                "ALL": round(sum(v[0] * v[i] for v in groups.values()) /
                             sum(v[0] for v in groups.values()), 6),
                "ALL_star": round(sum(v[i] for v in groups.values()) / 4, 6)}
    return out


def _state_dict_metrics(hyps_open, hyps_closed, test_ids, ctest_ids, manifest):
    if set(hyps_open) != set(test_ids) or set(hyps_closed) != set(test_ids):
        raise ValueError("missing or extra predictions")
    all_rows = _rows_with_align(hyps_open, test_ids, manifest, "TEST", M.dsr_normalize)
    ctest_rows = _rows_with_align(hyps_open, ctest_ids, manifest, "CTEST", M.dsr_normalize)
    closed_rows = _rows_with_align(hyps_closed, test_ids, manifest, "TEST", M.dsr_normalize)
    closed_ctest_rows = _rows_with_align(hyps_closed, ctest_ids, manifest, "CTEST", M.dsr_normalize)
    res = {
        "decode": {"open": "greedy_open_v1", "closed": "prefix_tree_closed_v1"},
        "TEST": {"open": _report_metrics(all_rows), "closed": _report_metrics(closed_rows)},
        "CTEST": {"open": _report_metrics(ctest_rows), "closed": _report_metrics(closed_ctest_rows)},
    }
    return res


def _train_unit(a, proto, combo, variant, unit_dir):
    cfg_raw, digest = L.load_pinned_config()
    cfg = L.parse_config(cfg_raw)
    from src.train import run_table1_extra as X
    D.init_rng(42)
    device = a.device
    model = D.build_unit_model(a.model_dir, variant, seed=42, device=device)
    opt, trainable = X.make_optimizer(model, variant, cfg)
    pool = proto["pools"][combo]
    train_ids, val_ids = pool["train"], pool["val"]
    plan = L.plan_steps(len(train_ids), cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: L.lr_scale(s, plan["total_steps"], cfg.raw["warmup_fraction"]))
    proc = WhisperProcessor = __import__("transformers").WhisperProcessor.from_pretrained(
        str(a.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    paths = audio_paths(proto["manifest"], a.audio_root, a.model_dir)
    words = load_lexicon_words(a.vocab)
    M.verify_lexicon("uaspeech_full_449", words)
    lex = {M.dsr_normalize(w) for w in words}
    from src.exp import gate_b_smoke as GB
    allowed = GB.make_allowed_fn(GB.build_trie(tok, words), eot)
    man = proto["manifest"]

    @lru_cache(maxsize=FEATURE_CACHE_ENTRIES)
    def load(u):
        x, sr = __import__("soundfile").read(str(paths[u]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000 or len(x) == 0:
            raise RuntimeError("unexpected WAV length or sample rate")
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    def feats(u):
        return load(u)

    def labels(sub):
        return D.V2._pad_labels([L.build_labels(tok, man[u]["word"] or "", eot)
                                 for u in sub]).to(device)

    def train_step(batch):
        model.train()
        parts = L.accum_micro_batches(batch, cfg.raw["grad_accum"])
        total = 0.0
        for sub in parts:
            x = torch.stack([feats(u) for u in sub]).to(device)
            y = labels(sub)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                loss = model(input_features=x, labels=y).loss
            (loss / len(parts)).backward()
            total += float(loss.detach()) / len(parts)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        return total

    def evaluate(_):
        if a.selection_metric == "val_wer":
            # Open greedy, pooled over *only* the mixed validation split.
            h = infer(val_ids)
            counts = [M.wer_counts(M.dsr_normalize(man[u]["word"]), M.dsr_normalize(h[u]))
                      for u in val_ids]
            score = sum(e for e, _ in counts) / sum(n for _, n in counts)
        else:
            score, _ = L._chunk_loss(model, val_ids, feats, labels, device)
        if not math.isfinite(score):
            raise FloatingPointError("non-finite validation score")
        return {"loss": score}

    engine = Engine(model, opt, sched,
                    dict(seed=42, per_device_batch_size=16,
                         steps_per_epoch=plan["steps_per_epoch"],
                         steps_per_eval=plan["steps_per_eval"],
                         max_epochs=cfg.raw["max_epochs"],
                         early_stopping_patience=4),
                    device=device)
    unit_dir = Path(unit_dir)
    unit_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    order = list(train_ids)
    rng.shuffle(order)

    @torch.no_grad()
    def infer(ids, closed=False):
        model.eval()
        out = {}
        for i in range(0, len(ids), 8):
            sub = ids[i:i + 8]
            x = torch.stack([feats(u) for u in sub]).to(device)
            kw = dict(max_new_tokens=64, num_beams=1, do_sample=False)
            if closed:
                kw["prefix_allowed_tokens_fn"] = allowed
            seq = model.generate(x, **kw)
            text = tok.batch_decode(seq, skip_special_tokens=True)
            for u, t in zip(sub, text, strict=True):
                out[u] = str(t).strip()
                if closed and M.dsr_normalize(out[u]) not in lex:
                    raise ValueError("empty or invalid closed hypothesis")
        return out

    restore = X.restore_or_train(engine, order, train_step, evaluate, unit_dir / "ckpt")
    val_ce = (engine.state.best_val_loss if a.selection_metric == "val_ce"
              else L._chunk_loss(model, val_ids, feats, labels, device)[0])
    if not math.isfinite(val_ce):
        raise FloatingPointError("non-finite restored CE")
    ho = infer(proto["test_ids"], False)
    hc = infer(proto["test_ids"], True)
    met = _state_dict_metrics(ho, hc, proto["test_ids"], proto["ctest_ids"], man)
    meta = {
        "combo": combo, "variant": variant, "seed": 42,
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "n_train": len(train_ids), "n_val": len(val_ids),
        "n_test": len(proto["test_ids"]), "n_ctest": len(proto["ctest_ids"]),
        "val_ce": float(val_ce), "selection_metric": a.selection_metric,
        "selection_score": float(engine.state.best_val_loss),
        "loaded_best_step": int(restore["loaded_best_step"]),
        "best_step": int(restore["best_step"]),
        "final_step": int(restore["final_step"]),
        "best_sha256": restore["best_sha256"],
        "config_sha256": digest,
        "test": met,
    }
    D._atomic_json(unit_dir / "table2b_unit.json", meta)
    print(f"[table2b] {combo} {variant} val_ce={meta['val_ce']:.6f} "
          f"TEST_open={met['TEST']['open']['overall']['patient_macro_wer']} "
          f"TEST_closed={met['TEST']['closed']['overall']['patient_macro_wer']}", flush=True)
    return meta


def build_report(out_dir: Path, report_dir: Path):
    units = {}
    for combo in CONFIGS:
        for variant in VARIANTS:
            p = out_dir / "units" / f"{combo.replace('+', '_')}__{variant}" / "table2b_unit.json"
            if p.is_file():
                units[f"{combo}|{variant}"] = json.loads(p.read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "report": "Table 2B independent Block-2 holdout (de-identified)",
        "protocol": {
            "training": "dysarthric B1+B3; control B1+B3 (D13+C13) or control B1+B2+B3 (D13+C123)",
            "test": "patient Block-2 only; CTEST canonical 155 and TEST 255 kept separate",
            "decode": ["greedy_open_v1", "prefix_tree_closed_v1"],
            "no_table1_weights": True, "seed": 42,
        },
        "expected_units": 4, "completed_units": len(units),
        "units": units,
        "pending_units": [f"{c}|{v}" for c in CONFIGS for v in VARIANTS
                          if f"{c}|{v}" not in units],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "table2b_block2_4units.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    L = ["# Table 2B independent Block-2 holdout (4 units, de-identified)\n",
         "\n- train: dysarthric B1+B3 + control B1+B3 (D13+C13) or control B1+B2+B3 (D13+C123).",
         "\n- test: patient Block-2 only; CTEST 155 vs TEST 255 reported separately.",
         "\n- dual decoding: greedy open + prefix-tree closed; no Table 1 weights.\n",
         "| combo | variant | TEST open Patient WER/CER | TEST closed Patient WER/CER | CTEST open Patient WER/CER | CTEST closed Patient WER/CER |",
         "|---|---|---|---|---|---|"]
    for combo in CONFIGS:
        for variant in VARIANTS:
            u = units.get(f"{combo}|{variant}")
            if not u:
                L.append(f"| {combo} | {variant} | — | — | — | — |")
                continue
            def cell(sub, dec):
                x = (u["test"][sub][dec]["overall"])
                return (f"{x['patient_macro_wer']:.6f}/{x['patient_macro_cer']:.6f}"
                        if x.get("patient_macro_wer") is not None else "—")
            L.append(f"| {combo} | {variant} | {cell('TEST','open')} | "
                     f"{cell('TEST','closed')} | {cell('CTEST','open')} | "
                     f"{cell('CTEST','closed')} |")
    (report_dir / "table2b_block2_4units.md").write_text("\n".join(L) + "\n",
                                                         encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["all", "train", "report"], default="all")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--report-dir", type=Path,
                    default=REPO / "experiments/table_2b_block2/reports")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--audio-root", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, default=DATA / "dsr_manifest.csv.gz")
    ap.add_argument("--block2-split", type=Path, default=BASE / "block2_split.csv")
    ap.add_argument("--block2-ctest", type=Path, default=BASE / "block2_ctest_pbdsr2024.csv")
    ap.add_argument("--canonical-prompts", type=Path,
                    default=BASE / "canonical_155_prompts.json")
    ap.add_argument("--vocab", type=Path, default=DATA / "dsr_vocab_freq.csv.gz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selection-metric", choices=("val_ce", "val_wer"), default="val_ce",
                    help="val_wer selects by mixed-validation open greedy pooled WER")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    proto = build_protocol(a.manifest, a.block2_split, a.block2_ctest,
                           a.canonical_prompts)
    if a.check_only:
        print(json.dumps({
            "status": "CHECK_ONLY_PASS", "counts": proto["counts"],
            "train_test_overlap": 0,
            "control_b2_in_D13_C13_train": 0,
            "ctest_subset_of_test": True,
            "ctest_control_rows": 0,
            "decoders": ["greedy_open_v1", "prefix_tree_closed_v1"],
            "configs": list(CONFIGS), "variants": list(VARIANTS),
        }, ensure_ascii=False, indent=2))
        return 0
    if a.mode in ("all", "train"):
        if a.out_dir is None or a.model_dir is None or not a.audio_root:
            raise SystemExit("train needs --out-dir/--model-dir/--audio-root")
        a.out_dir.mkdir(parents=True, exist_ok=True)
        if D.sha256_file(a.model_dir / "model.safetensors") != D.BASE_MODEL_SHA:
            raise ValueError("expected the original Whisper base")
        M.verify_lexicon("uaspeech_full_449", load_lexicon_words(a.vocab))
        for combo in CONFIGS:
            for variant in VARIANTS:
                udir = a.out_dir / "units" / f"{combo.replace('+', '_')}__{variant}"
                key = {"combo": combo, "variant": variant, "selection": a.selection_metric,
                       "pool": hashlib.sha256(json.dumps(proto["pools"][combo]).encode()).hexdigest(),
                       "manifest": D.sha256_file(a.manifest), "base": D.BASE_MODEL_SHA,
                       "runner": D.sha256_file(__file__), "code": D.code_digest()}
                identity = udir / "identity.json"
                if identity.is_file():
                    if json.loads(identity.read_text(encoding="utf-8")) != key:
                        raise ValueError("incompatible Table 2B unit, use a fresh --out-dir")
                elif udir.exists() and any(udir.iterdir()):
                    raise ValueError("unverified existing Table 2B checkpoint")
                else:
                    D._atomic_json(identity, key)
                done = udir / "table2b_unit.json"
                if done.is_file():
                    saved = json.loads(done.read_text(encoding="utf-8"))
                    if ((saved["combo"], saved["variant"], saved["selection_metric"]) !=
                            (combo, variant, a.selection_metric)
                            or saved["best_sha256"] != D.sha256_file(udir / "ckpt/best.pt")):
                        raise ValueError("Table 2B cached unit mismatch")
                    continue
                _train_unit(a, proto, combo, variant, udir)
    if a.mode in ("all", "report"):
        if a.out_dir is None:
            raise SystemExit("report needs --out-dir")
        r = build_report(a.out_dir, a.report_dir)
        print(f"[table2b] report completed={r['completed_units']}/4 "
              f"pending={len(r['pending_units'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
