"""Interruptible training engine (C0-4 + 0.5-epoch full-state checkpointing).

The engine knows nothing about Whisper. It drives a caller-supplied loop:

    engine = Engine(model, optimizer, scheduler, cfg, device)
    engine.run(order, train_step_fn, evaluate_fn)

``train_step_fn(batch_indices)`` must perform one optimiser step and return the
loss. ``evaluate_fn(split)`` must return ``{"per_speaker": {spk: (wer, n_words,
loss, n_tokens)}}`` so the B2 control-only diagnostic can be computed from the two
real control ids rather than a merged pseudo-speaker.

State is written as a single ``ckpt.pt`` swapped in with ``os.replace``, so a
process killed mid-write leaves the previous snapshot intact and complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch


def file_sha256(path) -> str:
    """sha256 of a snapshot file, streamed (a ckpt.pt is ~1-4 GB)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class TrainState:
    epoch: float = 0.0
    global_step: int = 0
    best_val_loss: float = float("inf")
    best_step: int = -1
    patience: int = 0
    batch_offset: int = 0
    eval_index: int = 0
    history: list = field(default_factory=list)
    ctrl_history: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


def rng_snapshot() -> dict:
    snap = {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    return snap


def rng_restore(snap: dict) -> None:
    random.setstate(snap["python"])
    np.random.set_state(snap["numpy"])
    # set_rng_state insists on a CPU ByteTensor. Loading the snapshot with
    # map_location="cpu" keeps it that way; coerce anyway so a snapshot restored
    # after an explicit device move cannot raise on the resume path, which is the
    # one path nobody can retry for free.
    torch.set_rng_state(snap["torch"].detach().to("cpu", torch.uint8))
    if "cuda" in snap and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [s.detach().to("cpu", torch.uint8) for s in snap["cuda"]])


def control_diagnostics(per_speaker: dict) -> dict:
    """Equal-weight Macro WER and token-weighted loss over the control speakers.

    ``per_speaker`` maps a real anonymous speaker id to
    ``(wer, n_ref_words, mean_loss, n_tokens)``. Controls are never merged into a
    synthetic ``"diag"`` speaker: each keeps its own identity, and the macro WER is
    the unweighted mean of the per-speaker WERs while the loss is weighted by the
    number of target tokens, which is what a token-level mean actually is.
    """
    if not per_speaker:
        raise ValueError("no control speakers supplied")
    wers = [v[0] for v in per_speaker.values()]
    total_tokens = sum(v[3] for v in per_speaker.values())
    if total_tokens <= 0:
        raise ValueError("control speakers carry zero target tokens")
    weighted = sum(v[2] * v[3] for v in per_speaker.values()) / total_tokens
    return {
        "speakers": sorted(per_speaker),
        "n_speakers": len(per_speaker),
        "per_speaker_wer": {k: v[0] for k, v in per_speaker.items()},
        "macro_wer_equal_weight": sum(wers) / len(wers),
        "token_weighted_loss": weighted,
        "total_target_tokens": total_tokens,
    }


class Interrupted(Exception):
    """Raised by the test hook to simulate a booking window expiring."""


class Engine:
    def __init__(self, model, optimizer, scheduler, cfg, device="cpu", scaler=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.cfg = cfg
        self.device = device
        self.state = TrainState()
        self.seed = int(cfg.get("seed", 42))
        self.steps_per_epoch = int(cfg["steps_per_epoch"])
        self.steps_per_eval = int(cfg["steps_per_eval"])
        self.max_epochs = int(cfg["max_epochs"])
        self.patience_limit = int(cfg["early_stopping_patience"])
        self.eval_hook = None

    # -- persistence ----------------------------------------------------
    def save(self, ckpt_dir, is_best: bool = False) -> Path:
        d = Path(ckpt_dir)
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "state": self.state.as_dict(),
            "rng": rng_snapshot(),
            "seed": self.seed,
        }
        if self.scaler is not None:
            payload["scaler"] = self.scaler.state_dict()
        tmp = d / "ckpt.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, d / "ckpt.pt")          # atomic swap
        # best.pt is written ONLY when this evaluation set a new best. It used to be
        # rewritten on every save, which replaced the best weights with the current
        # (possibly worse) ones while state.best_step still pointed at the earlier
        # step -- restoring "best" then silently scored the last-step model.
        if is_best and self.state.best_step >= 0:
            best = d / "best.pt.tmp"
            torch.save({"model": self.model.state_dict(),
                        "state": self.state.as_dict()}, best)
            os.replace(best, d / "best.pt")
        (d / "state.json").write_text(
            json.dumps(self.state.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8")
        return d / "ckpt.pt"

    def load_best(self, ckpt_dir) -> dict:
        """Restore ``best.pt`` and prove it is the step the state recorded.

        Returns ``best_step / final_step / loaded_best_step / ckpt_sha256 /
        best_sha256``. A missing ``best.pt`` or a step mismatch raises: inference
        must never silently run on last-step weights while the ledger claims an
        intermediate best.
        """
        d = Path(ckpt_dir)
        best_path = d / "best.pt"
        ckpt_path = d / "ckpt.pt"
        if self.state.best_step < 0:
            raise ValueError("no best_step recorded; best.pt cannot be verified")
        if not best_path.exists():
            raise FileNotFoundError(
                f"{best_path}: best.pt is missing; refusing to run inference")
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        st = payload.get("state") or {}
        loaded_best_step = int(st.get("best_step", -1))
        if loaded_best_step != int(self.state.best_step):
            raise ValueError(
                f"best.pt records best_step={loaded_best_step} but the engine state "
                f"expects {self.state.best_step}")
        self.model.load_state_dict(payload["model"])
        self.best_restored = loaded_best_step
        return {
            "best_step": int(self.state.best_step),
            "final_step": int(self.state.global_step),
            "loaded_best_step": loaded_best_step,
            "ckpt_sha256": file_sha256(ckpt_path) if ckpt_path.exists() else None,
            "best_sha256": file_sha256(best_path),
        }

    def load(self, ckpt_dir) -> bool:
        p = Path(ckpt_dir) / "ckpt.pt"
        if not p.exists():
            return False
        payload = torch.load(p, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.state = TrainState(**payload["state"])
        if self.scaler is not None and "scaler" in payload:
            self.scaler.load_state_dict(payload["scaler"])
        rng_restore(payload["rng"])
        return True

    # -- loop -----------------------------------------------------------
    def run(self, order, train_step_fn, evaluate_fn, ckpt_dir=None) -> dict:
        total_steps = self.steps_per_epoch * self.max_epochs
        order = list(order)

        while self.state.global_step < total_steps:
            if self.state.batch_offset >= len(order):
                self.state.batch_offset = 0

            batch = order[self.state.batch_offset:
                          self.state.batch_offset + int(self.cfg["per_device_batch_size"])]
            if not batch:
                self.state.batch_offset = 0
                continue

            loss = train_step_fn(batch)
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite training loss at step "
                                         f"{self.state.global_step}: {loss}")
            if self.scaler is not None:
                # v0.3.2 fp16: train_step did scale()->backward()->unscale_() and
                # clipped the unscaled grads; the scaler owns the optimizer step.
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

            self.state.global_step += 1
            self.state.batch_offset += len(batch)
            self.state.epoch = self.state.global_step / self.steps_per_epoch
            self.state.history.append(float(loss))

            if self.state.global_step % self.steps_per_eval == 0:
                val = evaluate_fn("val")
                self.state.eval_index += 1
                self.state.ctrl_history.append(val.get("control_summary"))
                improved = val["loss"] < self.state.best_val_loss
                if improved:
                    self.state.best_val_loss = float(val["loss"])
                    self.state.best_step = self.state.global_step
                    self.state.patience = 0
                else:
                    self.state.patience += 1
                if ckpt_dir:
                    self.save(ckpt_dir, is_best=improved)
                if self.eval_hook is not None:
                    self.eval_hook(self.state.eval_index, self)
                if self.state.patience >= self.patience_limit:
                    break

        restore = None
        if ckpt_dir and self.state.best_step >= 0:
            # v1.4: the run exits on the best snapshot, not on the last step.
            restore = self.load_best(ckpt_dir)
            if restore["loaded_best_step"] != int(self.state.best_step):
                raise AssertionError(
                    f"restored best_step {restore['loaded_best_step']} != "
                    f"recorded {self.state.best_step}")
        return {"global_step": self.state.global_step,
                "best_step": self.state.best_step,
                "best_val_loss": self.state.best_val_loss,
                "epochs_run": self.state.epoch,
                "evaluations": self.state.eval_index,
                "history": list(self.state.history),
                "restore": restore}
