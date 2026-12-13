"""Real-Whisper CPU selftest for the interrupt/resume protocol.

Loads the actual ``whisper-small.en`` checkpoint, wraps it in real PEFT LoRA,
feeds real UASpeech M5 audio through ``build_labels`` / the processor, and drives
``src/train/engine.py`` exactly as the wired trainer does (grad accumulation, no
autocast on CPU, 0.5-epoch validation, early stopping).

Three passes share one protocol:

* **continuous** - trains all ``steps_per_epoch * max_epochs`` steps in one go;
* **interrupted** - the same run, aborted by the eval hook immediately after the
  first validation point (i.e. after the 0.5-epoch snapshot was written);
* **resumed** - a brand new engine pointed at the directory that
  ``run_loso_exp001.resolve_ckpt_dir`` derives for ``(<root>, fold, system)``. It
  must find ``ckpt.pt`` there and execute *only* the remaining steps.

The resumed pass has to reproduce the continuous one step for step - training
loss, validation loss and the final weights, all ``max|delta| < 1e-6``.

Two harness traps this file deliberately avoids, because they produced the
misleading 3/8 of the first wired round:

1. ``loaded``/``resumed`` are read off the **resuming** invocation. Reading them
   off the interrupted one always yields ``False``/``0`` and looks like a lost
   snapshot.
2. ``history`` is taken from the resumed run **as returned**. ``Engine.load``
   restores ``state.history``, so the resumed ``history`` already carries the
   prefix; prepending ``eng_b.state.history`` on top shifts every offset and
   compares step *i* against step *i + 2*.

Every pass also re-seeds, so the continuous and interrupted runs start from
identical LoRA initialisation instead of the second one inheriting a warmed-up
global RNG (which by itself guarantees different weights).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import inspect
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.audits.common import build_speaker_map, load_salt, parse_filename  # noqa: E402
from src.train.engine import Engine, Interrupted, control_diagnostics  # noqa: E402
from src.train.run_loso_exp001 import (  # noqa: E402
    build_labels, resolve_ckpt_dir, train_and_evaluate)

CFG = {"seed": 42, "per_device_batch_size": 4, "steps_per_epoch": 4,
       "steps_per_eval": 2, "max_epochs": 2, "early_stopping_patience": 99}
SEED = int(CFG["seed"])
TOTAL_STEPS = CFG["steps_per_epoch"] * CFG["max_epochs"]
FOLD_ID, SYSTEM = "fold_00", "B1"
N_CHECKS = 8


class Suite:
    def __init__(self):
        self.tests = []

    def check(self, name, ok, detail=""):
        self.tests.append({"name": name, "passed": bool(ok), "detail": str(detail)[:200]})


class Run(NamedTuple):
    """One pass. ``loaded``/``resumed`` belong to *this* invocation only."""

    out: dict
    params: dict
    engine: object
    loaded: bool
    resumed: int
    steps_called: int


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

    def reseed():
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)

    reseed()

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
    if len(ids) < 16:
        # Engine.run() spins on an empty batch, so refuse before touching torch.
        raise SystemExit(f"only {len(ids)}/16 usable utterances found under "
                         f"{[str(p) for p in roots]} — check --manifest / --audio-root")
    train_ids, val_ids = ids[:12], ids[12:16]
    spk_of = {r["utt_id"]: r["spk_anon"] for r in sample}
    cohort_of = {r["utt_id"]: r["cohort"] for r in sample}

    def run(ckpt_dir, interrupt_at=None):
        reseed()                       # identical LoRA init for every pass
        model, _ = build(args.model_dir, device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        eng = Engine(model, opt, sched, CFG, device=device)
        loaded = bool(eng.load(ckpt_dir)) if ckpt_dir else False
        resumed = int(eng.state.global_step)
        progress = {"steps": 0}

        def _lab(chunk):
            seqs = [labs[u] for u in chunk]
            mx = max(len(s) for s in seqs)
            t = torch.full((len(seqs), mx), -100, dtype=torch.long)
            for i, s in enumerate(seqs):
                t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            return t

        def train_step(batch):
            progress["steps"] += 1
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
            with torch.no_grad():
                lab = _lab(val_ids)
                out = model(input_features=torch.stack([feats[u] for u in val_ids]), labels=lab)
                n = int((lab != -100).sum())
            per = {}
            for spk in sorted({spk_of[u] for u in val_ids if cohort_of[u] == "control"}):
                sel = [u for u in val_ids if spk_of[u] == spk]
                lab2 = _lab(sel)
                with torch.no_grad():
                    o = model(input_features=torch.stack([feats[u] for u in sel]), labels=lab2)
                    n2 = int((lab2 != -100).sum())
                per[spk] = (0.5, len(sel), float(o.loss.item()), n2)
            return {"loss": float(out.loss.item()) if n > 0 else float("inf"),
                    "per_speaker": per,
                    "control_summary": control_diagnostics(per) if per else None}

        if interrupt_at is not None:
            def hook(i, _e):
                if i == interrupt_at:
                    raise Interrupted("simulated booking-window expiry")
            eng.eval_hook = hook

        try:
            out = eng.run(train_ids, train_step, evaluate, ckpt_dir=ckpt_dir)
        except Interrupted:
            return Run(None, None, eng, loaded, resumed, progress["steps"])
        finals = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return Run(out, finals, eng, loaded, resumed, progress["steps"])

    s = Suite()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # two isolated roots, both resolved by the PRODUCTION layout helper
        ckpt_cont = resolve_ckpt_dir(root / "continuous", FOLD_ID, SYSTEM)
        ckpt_intr = resolve_ckpt_dir(root / "interrupted", FOLD_ID, SYSTEM)
        ckpt_file = ckpt_intr / "ckpt.pt"

        nesting_ok = (ckpt_cont is not None
                      and ckpt_cont.name == SYSTEM
                      and ckpt_cont.parent.name == FOLD_ID
                      and resolve_ckpt_dir(None, FOLD_ID, SYSTEM) is None)
        wiring_ok = "resolve_ckpt_dir(" in inspect.getsource(train_and_evaluate)

        cont = run(ckpt_cont)
        intr = run(ckpt_intr, interrupt_at=1)
        saved_before_hook = ckpt_file.exists()      # the snapshot must exist pre-abort
        resumed = run(ckpt_intr)

        s.check("real checkpoint was loaded on resume",
                bool(saved_before_hook and resumed.loaded
                     and nesting_ok and wiring_ok),
                f"{ckpt_file.relative_to(root)} written before the abort: "
                f"{saved_before_hook}; load() -> {resumed.loaded}; "
                f"layout {FOLD_ID}/{SYSTEM}: {nesting_ok}; "
                f"train_and_evaluate uses it: {wiring_ok}")

        s.check("resumed mid-run, not from scratch",
                intr.steps_called == 2
                and resumed.resumed == 2 and resumed.steps_called == TOTAL_STEPS - 2
                and cont.steps_called == TOTAL_STEPS,
                f"interrupted pass ran {intr.steps_called} steps; resume pass started at "
                f"step {resumed.resumed} and ran {resumed.steps_called} of {TOTAL_STEPS} "
                f"(continuous pass ran {cont.steps_called})")

        s.check("same optimiser step count",
                cont.out["global_step"] == resumed.out["global_step"],
                f"{cont.out['global_step']} vs {resumed.out['global_step']}")

        s.check("real val loss matches",
                abs(cont.out["best_val_loss"] - resumed.out["best_val_loss"]) < 1e-6,
                f"{cont.out['best_val_loss']:.8f} vs {resumed.out['best_val_loss']:.8f}")

        hist_a, hist_c = cont.out["history"], resumed.out["history"]
        if len(hist_a) == len(hist_c) == TOTAL_STEPS:
            hd = max(abs(a - c) for a, c in zip(hist_a, hist_c))
            hd_detail = f"max |delta| = {hd:.3e} over {len(hist_a)} steps"
        else:
            hd = float("inf")
            hd_detail = (f"length mismatch: continuous {len(hist_a)}, resumed {len(hist_c)} "
                         f"(restored prefix must not be prepended twice)")
        s.check("real training loss sequence identical", hd < 1e-6, hd_detail)

        same_keys = set(cont.params) == set(resumed.params)
        pd = (max(float((cont.params[k] - resumed.params[k]).abs().max())
                  for k in cont.params) if same_keys else float("inf"))
        s.check("real LoRA weights identical", pd < 1e-6,
                f"max |delta| = {pd:.3e} over {len(cont.params)} tensors")

        diag = [h for h in cont.engine.state.ctrl_history if h]
        s.check("C0-4 control diagnostics produced on real data",
                bool(diag) and len(diag) == cont.out["evaluations"],
                f"{len(diag)} non-null of {cont.out['evaluations']} evaluations")

        last = diag[-1] if diag else {}
        ctrl = last.get("speakers") or []
        s.check("C0-4 keeps distinct control speakers",
                len(ctrl) >= 1 and last.get("n_speakers") == len(ctrl)
                and "diag" not in ctrl and last.get("total_target_tokens", 0) > 0,
                f"{last.get('n_speakers')} speaker(s) {ctrl}, "
                f"{last.get('total_target_tokens')} target tokens")

    n_passed = sum(1 for t in s.tests if t["passed"])
    payload = {
        "schema_version": "1.0",
        "suite_name": "c0_real_whisper_selftest",
        "purpose": "real-Whisper interrupt/resume equivalence on the production ckpt path",
        "model": "openai/whisper-small.en (offline, CPU)",
        "device": device,
        "ckpt_layout": "<ckpt_root>/<fold>/<system>/ckpt.pt",
        "ckpt_resolver": "src/train/run_loso_exp001.py::resolve_ckpt_dir",
        "resume_protocol": {"fold": FOLD_ID, "system": SYSTEM,
                            "total_steps": TOTAL_STEPS, "interrupted_after_eval": 1,
                            "resumed_at_step": 2, "resume_steps_expected": TOTAL_STEPS - 2},
        "data": {"n_train": len(train_ids), "n_val": len(val_ids),
                 "steps_per_epoch": CFG["steps_per_epoch"],
                 "steps_per_eval": CFG["steps_per_eval"]},
        "n_tests": len(s.tests), "n_passed": n_passed,
        "all_passed": n_passed == N_CHECKS and all(t["passed"] for t in s.tests),
        "tests": s.tests,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps({"tests": f"{payload['n_passed']}/{payload['n_tests']}",
                      "all_passed": payload["all_passed"],
                      "failed": [t["name"] for t in s.tests if not t["passed"]]}, indent=2))
    if len(s.tests) != N_CHECKS:
        print(f"hard assert: expected {N_CHECKS} checks, built {len(s.tests)}", file=sys.stderr)
        return 2
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
