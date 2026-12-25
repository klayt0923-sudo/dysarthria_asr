"""EXP003 v2.0.1 engine (new file; src/train/engine.py is untouched).

P0-2 fixed FP16 GradScaler bookkeeping (recoverable overflow retries the same
batch, 3 consecutive overflows abort).
R2: explicit model.train() at every training-step start; evaluate_v2() must
restore train mode (asserted after every eval).
R4.1: BF16 (no GradScaler) hard gates — non-finite loss aborts BEFORE backward,
non-finite gradients / gradient norm abort BEFORE optimizer.step; nothing
(scheduler / dynamic_bias / successful_steps) advances and the failure reason
is written atomically to failure.json.
R4.2: strict checkpoint restore — exact adapter key set (0 missing / 0
unexpected), shape/dtype/finiteness equality and metadata
(variant/fold/seed/precision/config_sha256/base_sha256) equality.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch

from src.models.exp003_v2_adapters import (CheckpointMismatchError,
                                          apply_dynamic_bias, current_bias,
                                          v2_load_state_dict, v2_state_dict)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_json(path, payload) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def rng_snapshot() -> dict:
    snap = {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    return snap


def rng_restore(snap: dict) -> None:
    random.setstate(snap["python"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch"].detach().to("cpu", torch.uint8))
    if "cuda" in snap and torch.cuda.is_available():
        cuda_states = [s.detach().to("cpu", torch.uint8) for s in snap["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


class Interrupted(Exception):
    """Stop-after-eval hook (used by the M3 subprocess resume smoke)."""


class SoftStopRequested(RuntimeError):
    pass


class ScalerOverflowAbort(RuntimeError):
    """Three consecutive scaler overflows: hard stop (P0-2)."""


class NonFiniteLossError(RuntimeError):
    """Non-finite training loss (BF16/FP32 hard gate, before backward)."""


class NonFiniteGradError(RuntimeError):
    """Non-finite gradient or gradient norm before optimizer.step (BF16/FP32)."""


@dataclass
class V2TrainState:
    epoch: float = 0.0
    attempted_steps: int = 0
    successful_steps: int = 0
    overflow_skips: int = 0
    consecutive_overflows: int = 0
    best_val_loss: float = float("inf")
    best_step: int = -1
    patience: int = 0
    eval_index: int = 0
    history: list = field(default_factory=list)
    eval_history: list = field(default_factory=list)
    bias_trajectory: list = field(default_factory=list)
    scaler_scale: float = None

    def as_dict(self) -> dict:
        return asdict(self)


class EngineV2:
    def __init__(self, model, optimizer, scheduler, cfg, device="cpu", scaler=None,
                 meta=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.cfg = dict(cfg)
        self.device = device
        self.state = V2TrainState()
        self.variant = getattr(model, "_v2_handle", {}).get("variant")
        self.steps_per_epoch = int(cfg.get("steps_per_epoch", 1))
        self.patience_limit = int(cfg.get("early_stopping_patience", 4))
        self.max_consecutive_overflows = int(cfg.get("max_consecutive_overflows", 3))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
        self.seed = int(cfg.get("seed", 42))
        self.meta = {"variant": self.variant, "fold": cfg.get("fold"),
                     "seed": self.seed, "precision": cfg.get("precision"),
                     "config_sha256": cfg.get("config_sha256"),
                     "base_sha256": cfg.get("base_sha256")}
        if meta:
            self.meta.update(meta)
        self.eval_hook = None
        self.routes = {}

    # ------------------------------------------------------------------ io
    def _trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def _write_failure(self, ckpt_dir, exc) -> None:
        if ckpt_dir is None:
            return
        payload = {"reason": str(exc), "error_type": type(exc).__name__,
                   "variant": self.variant, "step_next": int(self.state.successful_steps + 1),
                   "attempted_steps": int(self.state.attempted_steps),
                   "successful_steps": int(self.state.successful_steps),
                   "overflow_skips": int(self.state.overflow_skips),
                   "meta": dict(self.meta), "time": time.time()}
        _atomic_json(Path(ckpt_dir) / "failure.json", payload)

    def save(self, ckpt_dir, is_best: bool = False) -> Path:
        d = Path(ckpt_dir)
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": v2_state_dict(self.model),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "state": self.state.as_dict(),
            "rng": rng_snapshot(),
            "seed": self.seed,
            "variant": self.variant,
            "meta": dict(self.meta),
        }
        tmp = d / "ckpt.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, d / "ckpt.pt")
        if is_best and self.state.best_step >= 0:
            best = d / "best.pt.tmp"
            torch.save({"model": v2_state_dict(self.model),
                        "state": self.state.as_dict(),
                        "variant": self.variant,
                        "meta": dict(self.meta)}, best)
            os.replace(best, d / "best.pt")
        _atomic_json(d / "state.json", self.state.as_dict())
        return d / "ckpt.pt"

    def _check_meta(self, payload, expected_meta=None):
        saved = payload.get("meta")
        expected = dict(self.meta if expected_meta is None else expected_meta)
        if saved is None:
            raise CheckpointMismatchError("checkpoint missing metadata (R4.2)")
        if dict(saved) != expected:
            raise CheckpointMismatchError(
                f"checkpoint metadata mismatch: saved={saved} expected={expected}")
        return saved, expected

    def load(self, ckpt_dir, expected_meta=None):
        p = Path(ckpt_dir) / "ckpt.pt"
        if not p.exists():
            return False
        ck = torch.load(p, map_location="cpu", weights_only=False)
        saved, expected = self._check_meta(ck, expected_meta)
        v2_load_state_dict(self.model, ck["model"], strict=True, meta=saved,
                           expected_meta=expected)
        self.optimizer.load_state_dict(ck["optimizer"])
        if self.scheduler is not None and ck.get("scheduler") is not None:
            self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.state = V2TrainState(**ck["state"])
        if ck.get("rng"):
            rng_restore(ck["rng"])
        return True

    def load_best(self, ckpt_dir, expected_meta=None) -> dict:
        d = Path(ckpt_dir)
        best_path = d / "best.pt"
        ckpt_path = d / "ckpt.pt"
        if self.state.best_step < 0:
            raise ValueError("no best_step recorded")
        if not best_path.exists():
            raise FileNotFoundError(f"{best_path}: best.pt missing")
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        saved, expected = self._check_meta(payload, expected_meta)
        st = payload.get("state") or {}
        loaded = int(st.get("best_step", -1))
        if loaded != int(self.state.best_step):
            raise CheckpointMismatchError(
                f"best.pt step {loaded} != recorded best_step {self.state.best_step}")
        v2_load_state_dict(self.model, payload["model"], strict=True, meta=saved,
                           expected_meta=expected)
        return {"best_step": int(self.state.best_step),
                "final_step": int(self.state.successful_steps),
                "loaded_best_step": loaded,
                "ckpt_sha256": file_sha256(ckpt_path) if ckpt_path.exists() else None,
                "best_sha256": file_sha256(best_path),
                "state": self.state.as_dict()}

    # -------------------------------------------------------------- helpers
    def _grads_nonfinite(self) -> bool:
        for p in self._trainable():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                return True
        return False

    def _do_eval(self, step_idx, evaluate_fn, ckpt_dir):
        ev = evaluate_fn() if evaluate_fn is not None else {}
        val = float(ev.get("val_ce_loss", float("nan")))
        if not (val == val) or val in (float("inf"), float("-inf")):
            exc = NonFiniteLossError(f"non-finite validation loss at step {step_idx}")
            self._write_failure(ckpt_dir, exc)
            raise exc
        improved = val < self.state.best_val_loss
        if improved:
            self.state.best_val_loss = val
            self.state.best_step = int(step_idx)
            self.state.patience = 0
        else:
            self.state.patience += 1
        self.state.eval_index += 1
        self.state.eval_history.append({
            "step": int(step_idx), "val_ce_loss": val,
            "val_patient_macro_wer": ev.get("val_patient_macro_wer"),
            "val_control_macro_wer": ev.get("val_control_macro_wer"),
            "improved": bool(improved)})
        if ckpt_dir is not None:
            self.save(ckpt_dir, is_best=improved)
        if self.eval_hook is not None:
            self.eval_hook(step_idx, self)
        return improved

    # ---------------------------------------------------------------- train
    def run(self, target_successful_steps: int, batch_provider, loss_fn, evaluate_fn,
            eval_steps=None, ckpt_dir=None, wall_clock=None):
        """Train until state.successful_steps == target_successful_steps.

        loss_fn(batch) may either return a differentiable loss (engine backward)
        or a detached scalar after doing per-micro-batch immediate backward
        (R2 external-backward path, signalled by loss.requires_grad == False).
        """
        eval_steps = set(int(x) for x in (eval_steps or []))
        t_start = time.time()
        steps_this_run = 0
        # Resuming an already early-stopped checkpoint must not run one extra step
        if self.patience_limit > 0 and self.state.patience >= self.patience_limit:
            return {"steps_this_run": 0,
                    "successful_steps": self.state.successful_steps,
                    "attempted_steps": self.state.attempted_steps,
                    "overflow_skips": self.state.overflow_skips,
                    "wall_seconds": round(time.time() - t_start, 3),
                    "state": self.state.as_dict()}
        try:
            while self.state.successful_steps < int(target_successful_steps):
                if self.patience_limit > 0 and self.state.patience >= self.patience_limit:
                    break
                step_idx = self.state.successful_steps + 1
                batch = batch_provider(step_idx)
                while True:
                    self.model.train()  # R2: explicit train mode every step
                    self.state.attempted_steps += 1
                    self.routes = {}
                    self.optimizer.zero_grad(set_to_none=True)
                    try:
                        loss = loss_fn(batch)
                    except NonFiniteLossError as exc:
                        self._write_failure(ckpt_dir, exc)
                        raise
                    external = not bool(loss.requires_grad)
                    if self.scaler is not None:
                        if not external:
                            self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        clip_norm = torch.nn.utils.clip_grad_norm_(
                            self._trainable(), self.max_grad_norm)
                        norm_bad = not bool(torch.isfinite(
                            torch.as_tensor(clip_norm, dtype=torch.float32)))
                        if self._grads_nonfinite() or norm_bad:
                            self.optimizer.zero_grad(set_to_none=True)
                            self.routes = {}
                            self.scaler.update()
                            self.state.overflow_skips += 1
                            self.state.consecutive_overflows += 1
                            self.state.scaler_scale = float(self.scaler.get_scale())
                            if self.state.consecutive_overflows >= self.max_consecutive_overflows:
                                raise ScalerOverflowAbort(
                                    f"{self.variant}: {self.state.consecutive_overflows} "
                                    f"consecutive scaler overflows at step {step_idx}")
                            continue  # retry the SAME effective batch
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.state.scaler_scale = float(self.scaler.get_scale())
                    else:
                        if not bool(torch.isfinite(loss.detach().float())):
                            exc = NonFiniteLossError(
                                f"{self.variant}: non-finite loss before backward at step {step_idx}")
                            self._write_failure(ckpt_dir, exc)
                            raise exc
                        if not external:
                            loss.backward()
                        clip_norm = torch.nn.utils.clip_grad_norm_(
                            self._trainable(), self.max_grad_norm)
                        norm_bad = not bool(torch.isfinite(
                            torch.as_tensor(clip_norm, dtype=torch.float32)))
                        if norm_bad or self._grads_nonfinite():
                            self.optimizer.zero_grad(set_to_none=True)
                            self.routes = {}
                            exc = NonFiniteGradError(
                                f"{self.variant}: non-finite grad/norm before optimizer.step "
                                f"at step {step_idx} (norm={clip_norm})")
                            self._write_failure(ckpt_dir, exc)
                            raise exc
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.state.successful_steps += 1
                    self.state.consecutive_overflows = 0
                    steps_this_run += 1
                    if self.steps_per_epoch > 0:
                        self.state.epoch = round(self.state.successful_steps / self.steps_per_epoch, 6)
                    self.state.history.append(float(loss.detach().float().item()))
                    apply_dynamic_bias(self.model, self.routes)
                    self.state.bias_trajectory.append(
                        {"step": int(self.state.successful_steps), "bias": current_bias(self.model)})
                    self.routes = {}
                    if step_idx in eval_steps:
                        self._do_eval(step_idx, evaluate_fn, ckpt_dir)
                        # R2: evaluate_v2() must restore the previous train mode
                        if not self.model.training:
                            raise AssertionError(
                                "evaluate_v2() must restore training mode after evaluation")
                    break
                if self.patience_limit > 0 and self.state.patience >= self.patience_limit:
                    break
        except Interrupted:
            pass
        return {"steps_this_run": steps_this_run,
                "successful_steps": self.state.successful_steps,
                "attempted_steps": self.state.attempted_steps,
                "overflow_skips": self.state.overflow_skips,
                "wall_seconds": round(time.time() - t_start, 3),
                "state": self.state.as_dict()}
