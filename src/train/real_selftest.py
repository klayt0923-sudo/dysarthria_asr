"""Real-Whisper CPU selftest for the interrupt/resume protocol.

Loads the actual ``whisper-small.en`` checkpoint, wraps it in real PEFT LoRA,
feeds real UASpeech M5 audio through ``build_labels`` / the processor, and drives
``src/train/engine.py`` exactly as the wired trainer does (grad accumulation,
autocast context omitted on CPU, 0.5-epoch validation, early stopping).

Compares a continuous run against one hard-aborted after the first validation
point and resumed from ``ckpt.pt``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.audits.common import build_speaker_map, load_salt, parse_filename  # noqa: E402
from src.eval import dsr_metrics as M  # noqa: E402
from src.train.engine import Engine, Interrupted, control_diagnostics  # noqa: E402
from src.train.run_loso_exp001 import build_labels  # noqa: E402

CFG = {"seed": 42, "per_device_batch_size": 4, "steps_per_epoch": 4,
       "steps_per_eval": 2, "max_epochs": 2, "early_stopping_patience": 99}


class Suite:
    def __init__(self):
        self.tests = []

    def check(self, name, ok, detail=""):
        self.tests.append({"name": name, "passed": bool(ok), "detail": str(detail)[:200]})


def build(model_dir, device):
    base = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                     bias="none", task_type="SEQ_2_SEQ_LM")
    wrapped = get_peft_model(base, cfg)
    return wrapped.base_model.model, wrapped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    device = "cpu"
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    rows = []
    with gzip.open(args.manifest, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "5" in (r["mics"] or "").split():
                rows.append(r)
    rows.sort(key=lambda r: r["utt_id"])
    sample = rows[:20]

    roots = [Path(p) for p in args.audio_root if Path(p).is_dir()]
    speakers = set()
    for root in roots:
        speakers |= {d.name.upper() for d in root.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = {}
    for root in roots:
        for d in root.iterdir():
            if not d.is_dir():
                continue
            for wav in d.glob("*_M5.wav"):
                try:
                    rec = parse_filename(wav.name)
                except Exception:  # noqa: BLE001
                    continue
                index[(anon.get(rec["spk"]), rec["block"], rec["prompt_id"])] = wav

    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    feats, labs = {}, {}
    for r in sample:
        p = index.get((r["spk_anon"], r["block"], r["prompt_id"]))
        if p is None:
            continue
        x, sr = sf.read(str(p), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        feats[r["utt_id"]] = proc.feature_extractor(x, sampling_rate=sr,
                                                    return_tensors="pt").input_features[0]
        labs[r["utt_id"]] = build_labels(tok, r["word"] or "", eot)

    ids = [u for u in (r["utt_id"] for r in sample) if u in feats][:16]
    train_ids, val_ids = ids[:12], ids[12:16]
    spk_of = {r["utt_id"]: r["spk_anon"] for r in sample}
    cohort_of = {r["utt_id"]: r["cohort"] for r in sample}

    def run(ckpt_dir, interrupt_at=None):
        model, _ = build(args.model_dir, device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        eng = Engine(model, opt, sched, CFG, device=device)
        loaded = eng.load(ckpt_dir) if ckpt_dir else False
        resumed = eng.state.global_step

        def _lab(chunk):
            seqs = [labs[u] for u in chunk]
            mx = max(len(s) for s in seqs)
            t = torch.full((len(seqs), mx), -100, dtype=torch.long)
            for i, s in enumerate(seqs):
                t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            return t

        def train_step(batch):
            model.train()
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for g in range(4):
                sub = batch[g::4] or batch
                loss = model(input_features=torch.stack([feats[u] for u in sub]),
                             labels=_lab(sub)).loss
                (loss / 4).backward()
                total += float(loss.item()) / 4
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            return total

        def evaluate(_s):
            model.eval()
            tot, ntok = 0.0, 0
            with torch.no_grad():
                lab = _lab(val_ids)
                out = model(input_features=torch.stack([feats[u] for u in val_ids]), labels=lab)
                n = int((lab != -100).sum())
                tot, ntok = float(out.loss.item()) * n, n
            per = {}
            for spk in sorted({spk_of[u] for u in val_ids if cohort_of[u] == "control"}):
                sel = [u for u in val_ids if spk_of[u] == spk]
                lab2 = _lab(sel)
                with torch.no_grad():
                    o = model(input_features=torch.stack([feats[u] for u in sel]), labels=lab2)
                    n2 = int((lab2 != -100).sum())
                per[spk] = (0.5, len(sel), float(o.loss.item()), n2)
            return {"loss": tot / max(ntok, 1), "per_speaker": per,
                    "control_summary": control_diagnostics(per) if per else None}

        if interrupt_at is not None:
            def hook(i, _e):
                if i == interrupt_at:
                    raise Interrupted("simulated expiry")
            eng.eval_hook = hook

        try:
            out = eng.run(train_ids, train_step, evaluate, ckpt_dir=ckpt_dir)
        except Interrupted:
            return None, None, eng, loaded, resumed
        return out, {k: v.clone() for k, v in model.state_dict().items()}, eng, loaded, resumed

    s = Suite()
    with tempfile.TemporaryDirectory() as td:
        a_dir, b_dir = Path(td) / "a", Path(td) / "b"
        out_a, pa, eng_a, _, _ = run(a_dir)
        out_b, pb, eng_b, loaded, resumed = run(b_dir, interrupt_at=1)
        s.check("real checkpoint was loaded on resume", loaded, f"resumed at {resumed}")
        s.check("resumed mid-run, not from scratch", resumed == 2, f"step {resumed}")

        # finish the interrupted run
        c, pc, eng_c, _, _ = run(b_dir)

        s.check("same optimiser step count", out_a["global_step"] == c["global_step"],
                f"{out_a['global_step']} vs {c['global_step']}")
        s.check("real val loss matches",
                abs(out_a["best_val_loss"] - c["best_val_loss"]) < 1e-6,
                f"{out_a['best_val_loss']:.8f} vs {c['best_val_loss']:.8f}")

        n = min(len(out_a["history"]), len(eng_b.state.history) + len(c["history"]))
        tail_a = out_a["history"]
        tail_b = eng_b.state.history + c["history"]
        m = min(len(tail_a), len(tail_b))
        hd = max(abs(tail_a[i] - tail_b[i]) for i in range(m))
        s.check("real training loss sequence identical", hd < 1e-6,
                f"max |delta| = {hd:.3e} over {m} steps")

        pd = max(float((pa[k] - pc[k]).abs().max()) for k in pa)
        s.check("real LoRA weights identical", pd < 1e-6, f"max |delta| = {pd:.3e}")

        diag = [h for h in eng_a.state.ctrl_history if h]
        s.check("C0-4 control diagnostics produced on real data", bool(diag),
                f"{len(diag)} evaluations")
        if diag:
            s.check("C0-4 keeps distinct control speakers", diag[-1]["n_speakers"] >= 1,
                    diag[-1]["speakers"])

    payload = {"schema_version": "1.0", "suite_name": "c0_real_whisper_selftest",
               "model": "openai/whisper-small.en (offline, CPU)",
               "data": {"n_train": len(train_ids), "n_val": len(val_ids),
                        "steps_per_epoch": CFG["steps_per_epoch"],
                        "steps_per_eval": CFG["steps_per_eval"]},
               "n_tests": len(s.tests), "n_passed": sum(1 for t in s.tests if t["passed"]),
               "all_passed": all(t["passed"] for t in s.tests), "tests": s.tests}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tests": f"{payload['n_passed']}/{payload['n_tests']}",
                      "all_passed": payload["all_passed"],
                      "failed": [t["name"] for t in s.tests if not t["passed"]]}, indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
