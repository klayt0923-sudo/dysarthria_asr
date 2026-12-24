#!/usr/bin/env python3
"""EXP003 v2.0 — synthetic single-T4 engineering smoke (conditional stage).

Synthetic features / synthetic token targets (NEVER mounts UASpeech audio or
manifest).  Synthetic durations & target lengths match UASpeech M5 statistics
(median 2.08 s, p90 4.10 s; target length 2-6 tokens: 2:173 3:158 4:92 5:24 6:2).
Batch shape aligned: micro_batch 4 x grad_accum 4 = 16; max_new_tokens 64.

Modes
  * single unit: --variant M1 --stages train,finalize [--resume] [--stop-after-eval N]
  * driver      : --driver  (runs M1, M2, M3(split after step 2), M4 subprocesses
                  with a hard wall-clock budget, writes combined d1_report.json)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.models.exp003_v2_adapters import (current_bias, valid_frame_mask_from_samples,  # noqa: E402
                                           v2_forward)
from src.train.engine_v2 import EngineV2, Interrupted  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402

DURATIONS_S = [1.03, 1.30, 1.60, 1.90, 2.10, 2.40, 2.90, 3.50, 4.10, 5.50, 6.00, 8.00]
LEN_HIST = [(2, 173), (3, 158), (4, 92), (5, 24), (6, 2)]
EOT_FALLBACK = None


def build_synthetic(tokenizer, seed: int = 42, n_train: int = 16, n_val: int = 10):
    """Synthetic train/val items (features 80x3000, token labels, speakers, severities)."""
    g = torch.Generator().manual_seed(int(seed) * 101 + 7)
    rng = random.Random(int(seed) * 101 + 11)
    eot = getattr(tokenizer, "eot_token_id", None) or tokenizer.convert_tokens_to_ids("<|endoftext|>")
    kinds = []
    for L, w in LEN_HIST:
        kinds.extend([L] * w)

    def make_item(idx, speaker, severity, cohort):
        dur = DURATIONS_S[idx % len(DURATIONS_S)]
        samples = int(round(dur * 16000))
        L = rng.choice(kinds)
        ids = torch.randint(100, 3000, (L - 1,), generator=g).tolist() + [int(eot)]
        ref_text = tokenizer.decode(ids, skip_special_tokens=True)
        feats = torch.randn(80, 3000, generator=g) * 0.35 - 0.5
        return {"id": idx, "utt_id": f"SYN_{int(idx):04d}", "speaker": speaker, "severity": severity, "cohort": cohort,
                "sample_count": samples, "labels": ids, "ref_text": ref_text,
                "features": feats}

    train_speakers = ["SPK_911", "SPK_912", "SPK_913", "SPK_914"]
    train_items = []
    for i in range(int(n_train)):
        spk = train_speakers[i % len(train_speakers)]
        meta = V2.BENCH_SPEAKERS[spk]
        train_items.append(make_item(i, spk, meta["severity"], meta["cohort"]))
    val_speakers = ["SPK_901", "SPK_902", "SPK_903", "SPK_904", "SPK_905"]
    val_items = []
    for i in range(int(n_val)):
        spk = val_speakers[i % len(val_speakers)]
        meta = V2.BENCH_SPEAKERS[spk]
        val_items.append(make_item(1000 + i, spk, meta["severity"], meta["cohort"]))
    return train_items, val_items


def _ckpt_dir(out_dir: Path, variant: str) -> Path:
    return out_dir / "variants" / variant / "ckpt"


def _add_timing(out_dir: Path, variant: str, seconds: float, tag: str):
    p = out_dir / "timings.json"
    data = json.loads(p.read_text()) if p.exists() else {}
    data.setdefault(variant, {})[tag] = round(float(seconds), 3)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _total_timing(out_dir: Path, variant: str) -> float:
    p = out_dir / "timings.json"
    if not p.exists():
        return 0.0
    return float(sum(json.loads(p.read_text()).get(variant, {}).values()))


def run_unit(args) -> int:
    from transformers import WhisperProcessor

    cfg, cfg_sha = V2.load_pinned_config(None)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vdir = out / "variants" / args.variant
    vdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = _ckpt_dir(out, args.variant)
    t_all = time.time()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    if device == "cuda":
        n = torch.cuda.device_count()
        if n != 1:
            raise SystemExit(f"smoke requires exactly 1 visible GPU, got {n}")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[smoke] device_count=1 name={gpu_name} ", flush=True)
    else:
        gpu_name = "cpu"
    proc = WhisperProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = proc.tokenizer
    train_items, val_items = build_synthetic(tok, seed=int(args.seed))
    print(f"[smoke] synthetic train={len(train_items)} val={len(val_items)} "
          f"cfg_sha={cfg_sha[:16]} variant={args.variant} stages={args.stages}", flush=True)

    model = V2.build_v2_model(args.model_dir, args.variant, seed=int(args.seed), device=device)
    params = V2.param_report(model)
    print(f"[smoke] trainable params={params['trainable_params']} breakdown={params['breakdown']}",
          flush=True)
    steps_total = int(cfg["smoke"]["steps"])
    opt = V2.make_optimizer(model, lr=float(cfg["training"]["lr"]),
                            betas=tuple(cfg["training"]["betas"]),
                            weight_decay=float(cfg["training"]["weight_decay"]))
    sched = V2.make_scheduler(opt, steps_total, float(cfg["training"]["warmup_fraction"]))
    scaler = V2.make_scaler(args.precision, device)
    engine = EngineV2(model, opt, sched,
                      {"steps_per_epoch": steps_total, "early_stopping_patience": 99,
                       "max_grad_norm": 1.0, "seed": int(args.seed),
                       "max_consecutive_overflows": 3}, device=device, scaler=scaler)
    if args.resume:
        ok = engine.load(ckpt_dir)
        print(f"[smoke] resume load={ok} successful_steps={engine.state.successful_steps} "
              f"attempted={engine.state.attempted_steps} overflows={engine.state.overflow_skips} "
              f"scale={engine.state.scaler_scale}", flush=True)
        if not ok:
            raise SystemExit("resume requested but ckpt.pt missing")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    wall_train = 0.0
    if "train" in stages:
        loss_fn = V2.make_train_loss_fn(model, tok, device, args.precision, routable_engine=engine)
        eval_fn = lambda: V2.evaluate_v2(model, val_items, tok, device, intervention=None,
                                         collect_stats=True)
        eval_steps = [int(x) for x in cfg["smoke"]["eval_steps"]]
        if args.stop_after_eval is not None:
            eval_steps = [int(args.stop_after_eval)]
            target = int(args.stop_after_eval)

            def hook(step_idx, eng):
                if int(step_idx) >= int(args.stop_after_eval):
                    raise Interrupted(f"stop after eval {step_idx}")
            engine.eval_hook = hook
        else:
            target = steps_total

        def batch_provider(step_idx):
            k = (int(step_idx) - 1) % len(train_items)
            order = [train_items[(i + k) % len(train_items)] for i in range(len(train_items))]
            return order

        res = engine.run(target, batch_provider, loss_fn, eval_fn, eval_steps=eval_steps,
                         ckpt_dir=ckpt_dir)
        wall_train = float(res["wall_seconds"])
        _add_timing(out, args.variant, wall_train, f"train_{args.stop_after_eval or 'full'}")
        print(f"[smoke] trained steps_this_run={res['steps_this_run']} "
              f"successful={res['successful_steps']} attempted={res['attempted_steps']} "
              f"overflows={res['overflow_skips']} wall={res['wall_seconds']}s", flush=True)
        if args.stop_after_eval is not None and "finalize" not in stages:
            (vdir / "state.json").write_text(
                json.dumps(engine.state.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            print("[smoke] stopped after eval (ckpt.pt saved); resume in a new process", flush=True)
            return 0

    if "finalize" not in stages:
        return 0

    # ---- finalize: restore best.pt, generate(64), telemetry, interventions ----
    t_fin = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if engine.state.best_step < 0:
        engine.load(ckpt_dir)
    restore = engine.load_best(ckpt_dir)
    state = engine.state.as_dict()
    state_summary = {k: state[k] for k in
                     ("attempted_steps", "successful_steps", "overflow_skips",
                      "scaler_scale", "best_step", "best_val_loss", "eval_index",
                      "consecutive_overflows")}
    evA = V2.evaluate_v2(model, val_items, tok, device, intervention=None, collect_stats=True)
    interventions = {}
    if args.variant == "M3":
        interventions["A"] = {k: evA[k] for k in
                              ("val_ce_loss", "val_patient_macro_wer",
                               "val_control_macro_wer", "per_severity_wer",
                               "edit_ref_counts", "per_speaker_wer")}
        for mode in ("B", "C", "D"):
            ev = V2.evaluate_v2(model, val_items, tok, device, intervention=mode,
                                collect_stats=True)
            interventions[mode] = {k: ev[k] for k in
                                   ("val_ce_loss", "val_patient_macro_wer",
                                    "val_control_macro_wer", "per_severity_wer",
                                    "edit_ref_counts", "per_speaker_wer",
                                    "router_stats")}
    peak_mb = (round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
               if device == "cuda" else None)
    report = {
        "experiment": "EXP003", "version": "v2.0", "mode": "smoke",
        "variant": args.variant, "seed": int(args.seed), "precision": args.precision,
        "max_new_tokens": V2.LOCKED_MAX_NEW_TOKENS,
        "config_sha256": cfg_sha, "device": device, "device_name": gpu_name,
        "device_count": 1 if device == "cuda" else 0,
        "params": params,
        "steps": {"target_successful_steps": int(cfg["smoke"]["steps"]),
                  "eval_steps": [int(x) for x in cfg["smoke"]["eval_steps"]],
                  "state": state_summary},
        "restore": {"best_step": restore["best_step"], "final_step": restore["final_step"],
                    "loaded_best_step": restore["loaded_best_step"],
                    "ckpt_sha256": restore["ckpt_sha256"],
                    "best_sha256": restore["best_sha256"],
                    "best_equals_loaded": restore["best_step"] == restore["loaded_best_step"],
                    "inference_model": f"best.pt@step{restore['loaded_best_step']}"},
        "val_A": evA,
        "interventions": interventions,
        "router_telemetry": evA.get("router_stats"),
        "per_layer_valid_frames": evA.get("per_layer_valid_frames"),
        "dynamic_bias_trajectory": state.get("bias_trajectory"),
        "dynamic_bias_current": current_bias(model),
        "eval_history": state.get("eval_history"),
        "peak_gpu_mem_mb": peak_mb,
        "nonfinite_count": V2.count_nonfinite({"val_A": evA, "restore": restore,
                                               "state": state_summary}),
        "timing": {"train_wall_seconds": round(_total_timing(out, args.variant), 3),
                   "steps_per_second": round(float(steps_total) / max(1e-6, _total_timing(out, args.variant)), 4)
                   if _total_timing(out, args.variant) > 0 else None,
                   "finalize_seconds": round(time.time() - t_fin, 3)},
        "elapsed_seconds": round(_total_timing(out, args.variant) + (time.time() - t_fin), 2),
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "stop_after_smoke": True,
    }
    report["status"] = "PASS" if (report["restore"]["best_equals_loaded"]
                                  and report["nonfinite_count"] == 0
                                  and restore["loaded_best_step"] == restore["best_step"]
                                  and state_summary["successful_steps"] >= steps_total
                                  and (args.variant != "M3" or len(interventions) == 4)) else "FAIL"
    (vdir / "unit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[smoke] FINALIZE " + json.dumps(
        {"variant": args.variant, "status": report["status"],
         "restore": report["restore"], "val_ce": evA["val_ce_loss"],
         "patient_wer": evA["val_patient_macro_wer"],
         "control_wer": evA["val_control_macro_wer"],
         "interventions": {k: (v.get("val_patient_macro_wer")) for k, v in interventions.items()},
         "nonfinite": report["nonfinite_count"], "peak_mb": peak_mb,
         "elapsed": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "PASS" else 2


def _run_sub(out_dir: Path, model_dir: str, device: str, precision: str, seed: int,
             variant: str, stages: str, extra, timeout: float, log_name: str):
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
           "--variant", variant, "--out-dir", str(out_dir), "--model-dir", model_dir,
           "--device", device, "--precision", precision, "--seed", str(seed),
           "--stages", stages, "--budget-seconds", "0"] + list(extra)
    log_path = logs / log_name
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("+ " + " ".join(cmd) + "\n")
        lf.flush()
        try:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 timeout=max(1.0, float(timeout)),
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
        except subprocess.TimeoutExpired:
            lf.write("\n[TIMEOUT]\n")
            return -9, str(log_path)
    return rc, str(log_path)


def drive(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    budget = float(args.budget_seconds)
    t0 = time.time()
    logf = out / "driver.log"

    def log(msg):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    device = args.device
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        assert torch.cuda.device_count() == 1, "single-GPU smoke only"

    def remaining():
        return budget - (time.time() - t0)

    failures = []
    plan = [("M1", "train,finalize", []), ("M2", "train,finalize", []),
            ("M3", "train", ["--stop-after-eval", "2"]),
            ("M3", "train,finalize", ["--resume"]),
            ("M4", "train,finalize", [])]
    attempt = 0
    for variant, stages, extra in plan:
        attempt += 1
        if remaining() <= 5:
            failures.append(f"budget exhausted before {variant}/{stages}")
            break
        tag = ("m3a" if (variant == "M3" and stages == "train") else
               "m3b" if variant == "M3" else variant.lower())
        log(f"start {variant} stages={stages} extra={extra} remaining={remaining():.1f}s")
        rc, lp = _run_sub(out, args.model_dir, device, args.precision, int(args.seed),
                          variant, stages, extra, remaining(),
                          f"{variant}_{tag}_a{attempt}.log")
        if rc != 0 and remaining() > 30:
            log(f"retry {variant} stages={stages} (first rc={rc})")
            rc, lp = _run_sub(out, args.model_dir, device, args.precision, int(args.seed),
                              variant, stages, extra, remaining(),
                              f"{variant}_{tag}_retry_a{attempt}.log")
        log(f"end {variant} stages={stages} rc={rc} log={lp}")
        if rc != 0:
            failures.append(f"{variant}/{stages} rc={rc}")
            break

    variants = {}
    for v in ("M1", "M2", "M3", "M4"):
        p = out / "variants" / v / "unit_report.json"
        variants[v] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    ok_variants = all(variants[v] is not None and variants[v].get("status") == "PASS"
                      for v in ("M1", "M2", "M3", "M4"))
    nonfinite = sum(int((variants[v] or {}).get("nonfinite_count", 0)) for v in variants)
    combined = {
        "experiment": "EXP003", "version": "v2.0", "mode": "smoke_t4",
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "device": device, "device_name": gpu_name,
        "device_count": 1 if device == "cuda" else 0,
        "precision": args.precision, "seed": int(args.seed),
        "max_new_tokens": V2.LOCKED_MAX_NEW_TOKENS,
        "budget_seconds": budget, "elapsed_seconds": round(time.time() - t0, 2),
        "status": "PASS" if (ok_variants and not failures and nonfinite == 0) else "FAILED",
        "failures": failures, "nonfinite_count": nonfinite,
        "variants": variants,
        "m3_resume": {"split_after_eval": 2, "real_subprocess_restart": True,
                      "m3_restart_steps": (variants.get("M3") or {}).get("steps")},
        "stop_after_smoke": True,
    }
    (out / "d1_report.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"DONE status={combined['status']} elapsed={combined['elapsed_seconds']}s failures={failures}")
    return 0 if combined["status"] == "PASS" else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--variant", choices=["M1", "M2", "M3", "M4"], default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=list(V2.PRECISIONS_V2), default="fp16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default="train,finalize")
    ap.add_argument("--stop-after-eval", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget-seconds", type=float, default=3600.0)
    args = ap.parse_args(argv)
    if args.driver:
        return drive(args)
    if not args.variant or not args.model_dir:
        raise SystemExit("--variant and --model-dir are required in unit mode")
    return run_unit(args)


if __name__ == "__main__":
    raise SystemExit(main())
