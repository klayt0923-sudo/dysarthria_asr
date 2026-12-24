"""EXP003 v2.0 engine (new file; src/train/engine.py is untouched).

P0-2 fixed FP16 GradScaler bookkeeping:
  * attempt / success / overflow-skip counters persisted in ckpt.pt + state.json;
  * scheduler, successful_steps, validation clock and dynamic_bias advance ONLY
    when the optimizer really updated parameters;
  * a recoverable overflow clears grads and the accumulated route counts, calls
    scaler.update(), retries the SAME effective batch and accumulates wall time;
  * 3 consecutive overflows abort with ScalerOverflowAbort.
  * dynamic_bias lives in the model buffers and is therefore saved in BOTH
    ckpt.pt and best.pt (model state) and restored by state_dict loads.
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

from src.models.exp003_v2_adapters import (apply_dynamic_bias, current_bias,
                                          v2_load_state_dict, v2_state_dict)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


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
    def __init__(self, model, optimizer, scheduler, cfg, device="cpu", scaler=None):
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
        self.eval_hook = None
        self.routes = {}

    # ------------------------------------------------------------------ io
    def _trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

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
        }
        tmp = d / "ckpt.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, d / "ckpt.pt")
        if is_best and self.state.best_step >= 0:
            best = d / "best.pt.tmp"
            torch.save({"model": v2_state_dict(self.model),
                        "state": self.state.as_dict(),
                        "variant": self.variant}, best)
            os.replace(best, d / "best.pt")
        (d / "state.json").write_text(
            json.dumps(self.state.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return d / "ckpt.pt"

    def load(self, ckpt_dir):
        p = Path(ckpt_dir) / "ckpt.pt"
        if not p.exists():
            return False
        ck = torch.load(p, map_location="cpu", weights_only=False)
        v2_load_state_dict(self.model, ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        if self.scheduler is not None and ck.get("scheduler") is not None:
            self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.state = V2TrainState(**ck["state"])
        if ck.get("rng"):
            rng_restore(ck["rng"])
        return True

    def load_best(self, ckpt_dir) -> dict:
        d = Path(ckpt_dir)
        best_path = d / "best.pt"
        ckpt_path = d / "ckpt.pt"
        if self.state.best_step < 0:
            raise ValueError("no best_step recorded")
        if not best_path.exists():
            raise FileNotFoundError(f"{best_path}: best.pt missing")
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        st = payload.get("state") or {}
        loaded = int(st.get("best_step", -1))
        if loaded != int(self.state.best_step):
            raise ValueError(f"best.pt step {loaded} != recorded best_step {self.state.best_step}")
        v2_load_state_dict(self.model, payload["model"])
        return {"best_step": int(self.state.best_step), "final_step": int(self.state.successful_steps),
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
            raise FloatingPointError(f"non-finite validation loss at step {step_idx}")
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

        batch_provider(step_idx) -> batch for the 1-based successful step idx.
        loss_fn(batch) -> scalar loss tensor (the caller opens v2_forward(routes=eng.routes)).
        eval_steps: iterable of absolute successful step numbers where eval runs.
        """
        eval_steps = set(int(x) for x in (eval_steps or []))
        t_start = time.time()
        steps_this_run = 0
        try:
            while self.state.successful_steps < int(target_successful_steps):
                step_idx = self.state.successful_steps + 1
                batch = batch_provider(step_idx)
                while True:
                    self.state.attempted_steps += 1
                    self.routes = {}
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(batch)
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self._trainable(), self.max_grad_norm)
                        if self._grads_nonfinite():
                            # recoverable overflow: discard grads + route counts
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
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self._trainable(), self.max_grad_norm)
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
                    traj = apply_dynamic_bias(self.model, self.routes)
                    self.state.bias_trajectory.append(
                        {"step": int(self.state.successful_steps), "bias": current_bias(self.model)})
                    self.routes = {}
                    if step_idx in eval_steps:
                        self._do_eval(step_idx, evaluate_fn, ckpt_dir)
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
