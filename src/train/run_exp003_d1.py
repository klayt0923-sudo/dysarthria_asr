"""EXP003 v0.3.1 — D1 entry: frozen D1-S0 smoke mode + strict budget gate.

Only the entry point changes; ``src/models/exp003_adapters.py`` is untouched.

v0.3.1 (S0):
S0-1  frozen D1-S0 smoke mode: fold_05 only, seed 42, V0-V6 (7 units); exactly 64
      train / 32 val utterances per variant, exactly 4 optimizer steps with
      validation after step 2 and step 4; V4 undergoes one real checkpoint
      interruption and resume; the entry stops afterwards and can never proceed to
      fold_08 or the formal D1.
S0-2  strict budget gate: the default D1 total is 45 GPU-h = 162,000 s; the smoke
      mode has its own cumulative cap of 3,600 s and live-deducts the shared D1
      ledger (d1_budget.json). Budget is re-checked at train / val / generate /
      router statistics / unit end, and after the charge at the end of every unit
      (so the last unit can no longer overshoot and still return PASS).
S0-3  verify-before-done + directory isolation: a unit is written to the done
      ledger only after budget, finite-value, router-collapse and best.pt-restore
      checks pass; the smoke and the formal D1 keep separate checkpoints, done
      ledgers, reports and stage identities, and share only d1_budget.json.

Retained from v0.3: G1-G6 (atomic budget ledger, sparse/dense router criteria,
device unification + real generate, fixed seed / model sha / param check /
identity + idempotent skip, Block-2 hard isolation, non-zero exit codes, NaN /
OOM detection, atomic failure report, telemetry).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CONFIG_PATH = REPO / "experiments/exp_003_innovation/exp003_config.yaml"
PINNED_CONFIG_SHA256 = "8e6267b6d52fc5a3ea26189b9ad6689d84dade53326cc4424a2f5275b277bcf6"
PINNED_MAX_NEW_TOKENS = 64
PROTOCOL_ID = "loso_15fold_v1_1"
ALLOWED_ROLES = ("train", "val")
FORBIDDEN_ROLES = ("test",)
FORBIDDEN_PROTOCOLS = ("block2_ctest_pbdsr2024",)
D1_GPU_HOURS_CAP = 45.0
D1_BUDGET_SECONDS = 45.0 * 3600.0          # 162,000 s (legacy lab-3090 budget)
D1_T4_SHARD_BUDGET_SECONDS = 144000.0      # 40 T4 GPU-h per shard
D1_T4_TOTAL_BUDGET_SECONDS = 504000.0      # 140 T4 GPU-h across the 4 shards
DEFAULT_MAX_SESSION_SECONDS = 39600.0      # 11 h Kaggle soft-stop (12 h hard cap)
PRECISIONS = ("bf16", "fp16", "fp32")
SMOKE_BUDGET_SECONDS = 3600.0              # 1 GPU-h hard cap for D1-S0
SMOKE_FOLD = "fold_05"
SMOKE_N_TRAIN = 64
SMOKE_N_VAL = 32
SMOKE_STEPS = 4
SMOKE_EVAL_STEPS = (2, 4)
SMOKE_INTERRUPT_VARIANT = "V4"
BALANCE_LAMBDA = 0.01
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")

_now = time.time                         # tests may monkeypatch this clock


class TestAccessError(RuntimeError):
    """Anything that tries to reach the outer test split, Block-2 or its recordings."""


class BudgetExceeded(RuntimeError):
    """The cumulative D1 GPU-hour cap (or the smoke cap) was exceeded."""


class ProtocolViolation(RuntimeError):
    """A protocol / isolation invariant was broken."""


class IdentityMismatch(ProtocolViolation):
    """A checkpoint or ledger entry belongs to a different run identity."""


class RouterCollapseError(RuntimeError):
    """The router collapsed (variant-specific criterion)."""


class SoftStopRequested(RuntimeError):
    """v0.3.2: session time budget reached — stop cleanly with exit code 0."""


# ---------------------------------------------------------------------------
# Atomic JSON helper + fingerprints
# ---------------------------------------------------------------------------
def atomic_write_json(path, payload) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)


def _load_json(path, default):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def model_fingerprint(model_dir) -> str:
    """sha256 over the sorted (relative path, size, content sha256) of a model dir."""
    root = Path(model_dir)
    if not root.is_dir():
        raise ProtocolViolation(f"model dir not found: {root}")
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ProtocolViolation(f"model dir is empty: {root}")
    for p in files:
        fh = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{p.relative_to(root).as_posix()}\t{p.stat().st_size}\t{fh}\n".encode())
    return h.hexdigest()


def params_digest(model) -> str:
    """sha256 over ``name:numel`` of every parameter (architecture fingerprint)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(f"{name}:{p.numel()}\n".encode())
    return h.hexdigest()


def unit_identity(fold_id, variant, cfg_sha, model_sha, seed, stage="d1", precision="bf16") -> str:
    raw = (f"{stage}|{fold_id}|{variant}|cfg={cfg_sha[:16]}|"
           f"model={model_sha[:16]}|seed={int(seed)}|prec={precision}")
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Frozen config
# ---------------------------------------------------------------------------
def load_pinned_config(path=None):
    """Load the single frozen config and verify its sha256."""
    import yaml

    p = Path(path).resolve() if path else CONFIG_PATH.resolve()
    if p != CONFIG_PATH.resolve():
        raise ProtocolViolation(
            f"only the frozen config {CONFIG_PATH.name} is accepted (got {p.name})")
    data = CONFIG_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINNED_CONFIG_SHA256:
        raise ProtocolViolation(
            f"frozen config sha256 mismatch: {digest} != {PINNED_CONFIG_SHA256}; "
            f"a config change needs a new spec version and a new pinned hash")
    cfg = yaml.safe_load(data)
    if cfg.get("protocol") != PROTOCOL_ID:
        raise ProtocolViolation(f"protocol {cfg.get('protocol')!r} is forbidden in D1")
    if "block2_ctest_pbdsr2024" not in (cfg.get("d1", {}).get("forbidden_protocols") or []):
        raise ProtocolViolation("config must list block2_ctest_pbdsr2024 as forbidden")
    if int(cfg["training"]["max_new_tokens"]) != PINNED_MAX_NEW_TOKENS:
        raise ProtocolViolation("max_new_tokens must be 64")
    if float(cfg["loss"]["lambda_bal"]) != BALANCE_LAMBDA:
        raise ProtocolViolation("lambda_bal must be 0.01")
    if float(cfg["d1"]["budget_gpu_hours"]) * 3600.0 != D1_BUDGET_SECONDS:
        raise ProtocolViolation("default D1 budget must be 45 GPU-h = 162,000 s")
    sm = cfg.get("smoke") or {}
    if (sm.get("fold") != SMOKE_FOLD or int(sm.get("seed", -1)) != 42
            or list(sm.get("variants", [])) != list(VARIANTS)
            or int(sm.get("n_train_utterances", -1)) != SMOKE_N_TRAIN
            or int(sm.get("n_val_utterances", -1)) != SMOKE_N_VAL
            or int(sm.get("optimizer_steps", -1)) != SMOKE_STEPS
            or [int(x) for x in sm.get("eval_steps", [])] != list(SMOKE_EVAL_STEPS)
            or sm.get("interrupt_resume_variant") != SMOKE_INTERRUPT_VARIANT
            or float(sm.get("hard_budget_seconds", -1)) != SMOKE_BUDGET_SECONDS):
        raise ProtocolViolation("smoke section is not the frozen D1-S0 config")
    print(f"[config] {p.name} sha256={digest[:16]}… variants={cfg['d1']['variants']}")
    return cfg, digest


# ---------------------------------------------------------------------------
# Budget ledger + live gate (G1 / S0-2)
# ---------------------------------------------------------------------------
class BudgetLedger:
    """Cumulative GPU-hour budget persisted atomically across sessions.

    ``used_seconds`` includes failed and interrupted attempts: the caller wraps
    every attempt in ``try/finally: ledger.charge(_now() - t0)``.
    """

    def __init__(self, path, total_seconds=D1_BUDGET_SECONDS):
        self.path = Path(path)
        self.total_seconds = float(total_seconds)
        data = _load_json(self.path, {})
        self.used_seconds = float(data.get("used_seconds", 0.0))
        self.attempts = int(data.get("attempts", 0))

    def remaining(self) -> float:
        return max(0.0, self.total_seconds - self.used_seconds)

    def charge(self, seconds: float) -> float:
        self.used_seconds += max(0.0, float(seconds))
        self.attempts += 1
        atomic_write_json(self.path, {
            "total_seconds": self.total_seconds,
            "used_seconds": round(self.used_seconds, 4),
            "remaining_seconds": round(self.remaining(), 4),
            "attempts": self.attempts,
        })
        return self.used_seconds

    def check(self) -> None:
        if self.remaining() <= 0.0:
            raise BudgetExceeded(
                f"budget exhausted: used {self.used_seconds:.1f}s of "
                f"{self.total_seconds:.0f}s")


class BudgetGate:
    """Live budget check during one attempt: used + elapsed-since-attempt-start."""

    def __init__(self, ledgers, now_fn=None):
        self.ledgers = list(ledgers)
        self._now = now_fn or _now
        self.t0 = self._now()
        self.stages = []

    def check(self, stage: str) -> None:
        self.stages.append(stage)
        elapsed = max(0.0, self._now() - self.t0)
        for ledger in self.ledgers:
            if ledger.used_seconds + elapsed > ledger.total_seconds + 1e-9:
                raise BudgetExceeded(
                    f"{stage}: budget exceeded: "
                    f"{ledger.used_seconds + elapsed:.3f}s > "
                    f"{ledger.total_seconds:.0f}s")


# ---------------------------------------------------------------------------
# Stage isolation (S0-3): smoke and formal D1 own separate trees
# ---------------------------------------------------------------------------
def stage_paths(out_dir, stage):
    base = Path(out_dir)
    shared_budget = base / "d1_budget.json"
    if stage == "smoke":
        root = base / "smoke"
        return {
            "stage": "smoke", "root": root, "shared_budget": shared_budget,
            "budget": root / "d1_s0_budget.json",
            "done": root / "d1_s0_done.json",
            "failure": root / "d1_s0_failure.json",
            "ckpt": root / "checkpoints",
            "identity": root / "stage_identity.json",
            "report": root / "d1_s0_report.json",
        }
    if stage == "d1":
        root = base / "d1"
        return {
            "stage": "d1", "root": root, "shared_budget": shared_budget,
            "budget": None,
            "done": root / "d1_done.json",
            "failure": root / "d1_failure.json",
            "ckpt": root / "checkpoints",
            "identity": root / "stage_identity.json",
            "report": root / "d1_report.json",
        }
    raise ValueError(f"unknown stage {stage!r}")


def write_stage_identity(paths, cfg_sha, model_sha, seed, precision="bf16") -> dict:
    payload = {"stage": paths["stage"], "config_sha256": cfg_sha,
               "model_sha256": model_sha, "seed": int(seed), "precision": precision}
    prev = _load_json(paths["identity"], None)
    if prev is not None and prev != payload:
        raise IdentityMismatch(
            f"{paths['identity']}: stage identity mismatch {prev} != {payload}")
    atomic_write_json(paths["identity"], payload)
    return payload


def pending_formal_units(out_dir, cfg, dev_folds=None, variants=None) -> int:
    done = _load_json(stage_paths(out_dir, "d1")["done"], {"units": {}})
    folds = list(dev_folds) if dev_folds is not None else list(cfg["d1"]["dev_folds"])
    varis = list(variants) if variants is not None else list(cfg["d1"]["variants"])
    total = len(folds) * len(varis)
    return total - len(done.get("units", {}))


def code_commit() -> str:
    """git commit of the running code (or 'unknown' when unavailable)."""
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def verify_unit_done(meta, ckpt_dir, ledgers, unit_id) -> bool:
    """S0-3: budget, finite values, router collapse and best.pt restore, in
    that order, BEFORE a unit may be written to the done ledger."""
    for ledger in ledgers:
        if ledger.used_seconds > ledger.total_seconds + 1e-9:
            raise BudgetExceeded(
                f"{unit_id}: budget exceeded at unit end: {ledger.used_seconds:.3f}s "
                f"> {ledger.total_seconds:.0f}s")
    val_ce = meta.get("val_ce_loss")
    if val_ce is None or not math.isfinite(float(val_ce)):
        raise FloatingPointError(f"{unit_id}: non-finite val_ce_loss {val_ce!r}")
    if meta.get("router_collapsed") is True:
        raise RouterCollapseError(f"{unit_id}: router collapse")
    if (meta.get("loaded_best_step") is None
            or meta.get("best_step") is None
            or int(meta["loaded_best_step"]) != int(meta["best_step"])):
        raise ProtocolViolation(
            f"{unit_id}: loaded_best_step {meta.get('loaded_best_step')} != "
            f"best_step {meta.get('best_step')}")
    if not (Path(ckpt_dir) / "best.pt").exists():
        raise ProtocolViolation(f"{unit_id}: best.pt missing under {ckpt_dir}")
    return True


# ---------------------------------------------------------------------------
# Data helpers (train/val only) + Block-2 hard isolation (G5)
# ---------------------------------------------------------------------------
def load_manifest(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["utt_id"] in rows:
                raise ValueError(f"manifest utt_id duplicated: {r['utt_id']!r}")
            rows[r["utt_id"]] = r
    return rows


def load_fold_roles(path):
    roles = defaultdict(dict)
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["fold_id"], r["spk_anon"])
            if key in seen:
                raise ValueError(f"duplicate fold record {key}")
            seen.add(key)
            roles[r["fold_id"]][r["spk_anon"]] = r["role"]
    return dict(roles)


def load_val_severity(path):
    sev = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["role"] == "val" and r["cohort"] == "dysarthric":
                sev[r["fold_id"]][r["spk_anon"]] = r["severity_band"]
    return dict(sev)


def select_dev_folds(folds_csv, seed=42, n_folds=2):
    """Pick n_folds whose val dysarthric speakers cover the most severity bands.

    On loso_15fold.csv there are 26 fold pairs that cover all four bands; the
    seed=42 shuffle tie-break selects fold_05 and fold_08.
    """
    import itertools

    sev = load_val_severity(folds_csv)
    folds = sorted(sev)
    best, cands = -1, []
    for combo in itertools.combinations(folds, n_folds):
        cov = len({b for f in combo for b in sev[f].values()})
        if cov > best:
            best, cands = cov, [combo]
        elif cov == best:
            cands.append(combo)
    rng = random.Random(seed)
    rng.shuffle(cands)
    return list(cands[0]), best


def _deterministic_subset(pool, n, seed):
    pool = sorted(pool)
    if len(pool) < int(n):
        raise ProtocolViolation(
            f"smoke pool has {len(pool)} ids but {n} are required")
    rng = random.Random(int(seed))
    rng.shuffle(pool)
    return pool[:int(n)]


def load_block2_reserved(cfg=None, paths=None):
    """(spk_anon, block) pairs that Block-2 reserves as its test split."""
    if paths is None:
        if cfg is not None and cfg.get("d1", {}).get("block2_reserved_files"):
            paths = [REPO / rel for rel in cfg["d1"]["block2_reserved_files"]]
        else:
            paths = [REPO / "experiments/exp_001_baseline/block2_split.csv",
                     REPO / "experiments/exp_001_baseline/block2_ctest_pbdsr2024.csv"]
    reserved = set()
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise ProtocolViolation(f"Block-2 reserved list missing: {p}")
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                role = r.get("role", r.get("split", ""))
                if role == "test":
                    reserved.add((r["spk_anon"], r["block"]))
    if not reserved:
        raise ProtocolViolation("Block-2 reserved list is empty")
    return reserved


def assert_no_block2_leak(ids, manifest, reserved) -> bool:
    """Raise if any id belongs to a Block-2 reserved recording."""
    if not reserved:
        return True
    bad = sorted({u for u in ids
                  if (manifest[u].get("spk_anon"), manifest[u].get("block")) in reserved})
    if bad:
        raise TestAccessError(
            f"{len(bad)} Block-2 reserved recording(s) entered train/val, e.g. "
            f"{bad[:5]}")
    return True


def role_ids(manifest, fold_roles, fold_id, role, reserved=None):
    """M5 utterance ids of a fold's speakers with ``role``; test is forbidden.

    Block-2 reserved recordings are excluded from train/val (hard isolation); a
    caller that passes them explicitly is caught by ``assert_no_block2_leak``.
    """
    if role in FORBIDDEN_ROLES:
        raise TestAccessError(
            f"D1 is a train/val-only development screen; role {role!r} is forbidden")
    if role not in ALLOWED_ROLES:
        raise ValueError(f"role must be one of {ALLOWED_ROLES}, got {role!r}")
    spks = {s for s, r in fold_roles[fold_id].items() if r == role}
    ids = [u for u, rec in manifest.items()
           if rec["spk_anon"] in spks and "5" in (rec.get("mics") or "").split()]
    if reserved:
        ids = [u for u in ids
               if (manifest[u].get("spk_anon"), manifest[u].get("block")) not in reserved]
    return ids


def assert_no_test_leak(ids, manifest, fold_roles, fold_id):
    test_spks = {s for s, r in fold_roles[fold_id].items() if r == "test"}
    leaked = sorted({manifest[u]["spk_anon"] for u in ids} & test_spks)
    if leaked:
        raise TestAccessError(
            f"fold {fold_id}: ids include outer test speaker(s) {leaked}")
    return True


def guard_protocol(protocol_id):
    if protocol_id in FORBIDDEN_PROTOCOLS:
        raise TestAccessError(f"Block-2 protocol {protocol_id!r} is forbidden in D1")
    if protocol_id != PROTOCOL_ID:
        raise ProtocolViolation(f"unexpected protocol {protocol_id!r}")
    return True


# ---------------------------------------------------------------------------
# Router statistics (G2) — full validation set, Sparse vs Dense criteria
# ---------------------------------------------------------------------------
def router_is_collapsed(variant, stats, threshold):
    """Variant-specific collapse criterion.

    Dense (V5): every expert is always active, so the expert load is 1.0 by
    construction and must NOT be used; collapse means the gate *probability*
    concentrates (max mean prob >= threshold).

    Sparse (V3/V4): collapse requires BOTH a concentrated expert load and a
    concentrated gate probability (matches collapse_rules.sparse in the config).
    """
    if stats is None:
        return None
    if variant == "V5":
        return bool(float(stats["max_mean_prob"]) >= float(threshold))
    if variant in ("V3", "V4"):
        return bool(float(stats["max_expert_load"]) >= float(threshold)
                    and float(stats["max_mean_prob"]) >= float(threshold))
    return None


def full_val_router_stats(model, val_ids, feats_fn, labels_fn, device, module_b,
                          chunk: int = 8, budget_check=None):
    """Router statistics over the **full** validation id list (every chunk)."""
    import torch

    if module_b is None or not val_ids:
        return None
    if budget_check is not None:
        budget_check("router")
    probs_sum = None
    mask_sum = None
    entropy_sum = 0.0
    n = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(val_ids), chunk):
            part = val_ids[i:i + chunk]
            labs = labels_fn(part).to(device)
            model(input_features=torch.stack([feats_fn(u) for u in part]).to(device),
                  labels=labs)
            p = module_b._probs.detach()
            m = module_b._mask.detach()
            probs_sum = p.sum(dim=0) if probs_sum is None else probs_sum + p.sum(dim=0)
            mask_sum = m.sum(dim=0) if mask_sum is None else mask_sum + m.sum(dim=0)
            entropy_sum += float((-(p * p.clamp_min(1e-12).log()).sum(dim=-1)).sum().item())
            n += int(p.shape[0])
    mean_prob = (probs_sum / n).tolist()
    loads = (mask_sum / n).tolist()
    n_experts = len(mean_prob)
    ent_mean = entropy_sum / n
    return {
        "n_examples": n,
        "n_experts": n_experts,
        "top_k": int(module_b.top_k),
        "dense": bool(module_b.router.dense),
        "mean_prob_per_expert": [round(float(x), 6) for x in mean_prob],
        "routing_load_per_expert": [round(float(x), 6) for x in loads],
        "max_expert_load": round(float(max(loads)), 6),
        "max_mean_prob": round(float(max(mean_prob)), 6),
        "router_entropy_mean": round(ent_mean, 6),
        "router_entropy_normalised": round(ent_mean / math.log(n_experts), 6),
    }


# ---------------------------------------------------------------------------
# Training (one variant, one dev fold)
# ---------------------------------------------------------------------------
def train_variant(variant, *, model_factory, train_ids, val_ids, manifest, feats_fn,
                  labels_fn, decode_fn, cfg, ckpt_dir, device="cpu",
                  interrupt_after_eval=None, budget_seconds=None, log=None,
                  expected_base_params=None, identity=None, budget_check=None,
                  precision="bf16", soft_stop_at=None):
    """Train one variant on one dev fold and infer from its restored best.pt.

    ``precision`` in {"bf16","fp16","fp32"}: fp16 runs GradScaler with the
    scale -> unscale_ -> clip -> step -> update sequence and its state is part of
    ckpt.pt; validation and generate always stay fp32.
    """
    import torch
    from src.eval import dsr_metrics as M
    from src.models.exp003_adapters import inject_variant
    from .engine import Engine, Interrupted
    from .run_loso_exp001 import (_chunk_loss, accum_micro_batches,
                                  evaluate_validation, lr_scale)

    log = log or (lambda *a, **k: None)
    train_cfg = cfg["training"]
    seed = int(cfg["seed"])
    t0 = _now()

    # G4: fixed seed for every attempt (model init happens in the factory)
    torch.manual_seed(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    model = model_factory()
    base_params = sum(p.numel() for p in model.parameters())
    if expected_base_params is not None and int(base_params) != int(expected_base_params):
        raise ProtocolViolation(
            f"{variant}: base model has {base_params} parameters, expected "
            f"{expected_base_params}")
    handles = inject_variant(model, variant)
    model = model.to(device)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if identity is not None:
        id_path = ckpt_dir / "identity.json"
        if id_path.exists():
            prev = json.loads(id_path.read_text(encoding="utf-8")).get("identity")
            if prev != identity:
                raise IdentityMismatch(
                    f"{ckpt_dir}: checkpoint identity {prev} != {identity}")
        else:
            atomic_write_json(id_path, {"identity": identity})

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(f"{variant}: no trainable parameters")
    opt = torch.optim.AdamW(params, lr=float(train_cfg["lr"]),
                            betas=tuple(float(b) for b in train_cfg["betas"]),
                            weight_decay=float(train_cfg["weight_decay"]))
    eff = int(train_cfg["effective_batch"])
    steps_per_epoch = max(1, math.ceil(len(train_ids) / eff))
    max_epochs = int(train_cfg["max_epochs"])
    total_steps = steps_per_epoch * max_epochs
    evals_per_epoch = max(1, int(round(1.0 / float(train_cfg["eval_every_epochs"]))))
    steps_per_eval = max(1, steps_per_epoch // evals_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_scale(s, total_steps, float(train_cfg["warmup_fraction"])))

    accum = int(train_cfg["grad_accum"])
    balance_variants = set(cfg["loss"]["balance_variants"])
    lambda_bal = float(cfg["loss"]["lambda_bal"]) if variant in balance_variants else 0.0
    module_b = handles.get("module_b") if isinstance(handles, dict) else None

    # v0.3.2 precision: bf16 / fp16 (GradScaler) / fp32; validation+generate are fp32
    if precision not in PRECISIONS:
        raise ProtocolViolation(f"unknown precision {precision!r}")
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    if use_cuda and precision == "fp16":
        autocast_dtype = torch.float16
    elif use_cuda and precision == "bf16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = None              # fp32 or CPU fallback
    scaler = (torch.amp.GradScaler("cuda" if use_cuda else "cpu")
              if precision == "fp16" else None)

    def _labels(ids):
        # G3: labels always on the same device as the inputs
        return labels_fn(ids).to(device)

    def _budget_check():
        if budget_seconds is not None and (_now() - t0) > budget_seconds:
            raise BudgetExceeded(
                f"variant {variant}: exceeded {budget_seconds}s budget")

    def _gate(stage):
        # S0-2: budget re-checked at every stage
        if budget_check is not None:
            budget_check(stage)
        _budget_check()

    def train_step(batch):
        _gate("train")
        model.train()
        opt.zero_grad(set_to_none=True)
        micro = accum_micro_batches(batch, accum)
        total = 0.0
        for sub in micro:
            ctx = (torch.autocast("cuda", dtype=autocast_dtype)
                   if autocast_dtype is not None else contextlib.nullcontext())
            with ctx:
                out = model(input_features=torch.stack([feats_fn(u) for u in sub]).to(device),
                            labels=_labels(sub))
                loss = out.loss
            total_loss = loss
            if lambda_bal > 0.0 and module_b is not None:
                total_loss = loss + lambda_bal * module_b.balance_loss()
            if scaler is not None:
                scaler.scale(total_loss / len(micro)).backward()
            else:
                (total_loss / len(micro)).backward()
            total += float(total_loss.detach().item()) / len(micro)
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, float(train_cfg["max_grad_norm"]))
        if not math.isfinite(total):
            raise FloatingPointError(f"{variant}: non-finite training loss {total}")
        return total

    def macro_wer_fn(ids):
        _gate("generate")
        hyps = decode_fn(ids)
        rows = []
        for u, h in zip(ids, hyps):
            rn = M.dsr_normalize(manifest[u].get("word") or "")
            e, n = M.wer_counts(rn, M.dsr_normalize(h))
            rows.append({"spk_anon": manifest[u]["spk_anon"], "edits_word": e,
                         "n_ref_words": n})
        return M.macro_mean(M.speaker_rates(M.aggregate_by_speaker(rows, "word")))

    ctl_speakers = frozenset(manifest[u]["spk_anon"] for u in val_ids
                             if manifest[u].get("cohort") == "control")

    def evaluate(_split):
        _gate("val")
        res = evaluate_validation(model, val_ids, manifest, ctl_speakers,
                                  feats_fn, _labels, device, macro_wer_fn)
        if not math.isfinite(float(res["loss"])):
            raise FloatingPointError(f"{variant}: non-finite validation loss")
        return res

    engine = Engine(model, opt, sched,
                    {"seed": seed,
                     "per_device_batch_size": eff,
                     "steps_per_epoch": steps_per_epoch,
                     "steps_per_eval": steps_per_eval,
                     "max_epochs": max_epochs,
                     "early_stopping_patience": int(train_cfg["early_stopping_patience"])},
                    device=device, scaler=scaler)
    if (ckpt_dir / "ckpt.pt").exists():
        engine.load(ckpt_dir)
    start_step = int(engine.state.global_step)
    order = list(train_ids)
    random.Random(seed).shuffle(order)
    if interrupt_after_eval is not None or soft_stop_at is not None:
        def _hook(i, _e):
            if interrupt_after_eval is not None and i == interrupt_after_eval:
                raise Interrupted("simulated interruption")
            if soft_stop_at is not None and _now() >= soft_stop_at:
                raise SoftStopRequested(
                    f"{variant}: session soft stop at eval {i}")
        engine.eval_hook = _hook

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    result = engine.run(order, train_step, evaluate, ckpt_dir=ckpt_dir)

    restore = result.get("restore")
    if not restore:
        raise RuntimeError(f"{variant}: best.pt was not restored")
    if int(restore["loaded_best_step"]) != int(result["best_step"]):
        raise AssertionError("loaded_best_step != best_step")

    # final metrics on the restored best weights, val only (fp32)
    val_ce, n_tok = _chunk_loss(model, val_ids, feats_fn, _labels, device)
    if not math.isfinite(float(val_ce)):
        raise FloatingPointError(f"{variant}: non-finite final val CE loss")
    by_spk = {}
    for u in val_ids:
        by_spk.setdefault(manifest[u]["spk_anon"], []).append(u)
    per_spk_wer = {spk: macro_wer_fn(ids) for spk, ids in by_spk.items()}
    patient = [s for s in by_spk if manifest[by_spk[s][0]].get("cohort") == "dysarthric"]
    control = [s for s in by_spk if manifest[by_spk[s][0]].get("cohort") == "control"]

    def _mean(values):
        return float(sum(values) / len(values)) if values else None

    # G2: router statistics over the FULL validation set + variant-specific collapse
    stats = full_val_router_stats(model, val_ids, feats_fn, _labels, device,
                                  module_b, budget_check=_gate) \
        if module_b is not None else None
    threshold = float(cfg["d1"]["abort"]["collapse_max_expert_load"])
    collapsed = (router_is_collapsed(variant, stats, threshold)
                 if module_b is not None else None)

    # S0-2: unit-end budget check before the meta is returned
    _gate("unit_end")

    elapsed = _now() - t0
    steps_done = int(result["global_step"]) - start_step
    peak_mb = None
    if device == "cuda" and torch.cuda.is_available():
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)

    return {
        "variant": variant,
        "best_step": result["best_step"],
        "final_step": restore["final_step"],
        "loaded_best_step": restore["loaded_best_step"],
        "ckpt_sha256": restore["ckpt_sha256"],
        "best_sha256": restore["best_sha256"],
        "inference_model": f"best.pt@step{restore['loaded_best_step']}",
        "best_eval": result["best_val_loss"] if result["best_step"] >= 0 else None,
        "epochs_run": result["epochs_run"],
        "evaluations": result["evaluations"],
        "val_ce_loss": val_ce,
        "val_ce_tokens": n_tok,
        "val_patient_macro_wer": _mean([per_spk_wer[s] for s in patient]),
        "val_control_macro_wer": _mean([per_spk_wer[s] for s in control]),
        "router_stats": stats,
        "router_collapsed": collapsed,
        "base_params": int(base_params),
        "peak_gpu_mem_mb": peak_mb,
        "steps_this_run": steps_done,
        "elapsed_s": round(elapsed, 3),
        "steps_per_s": round(steps_done / elapsed, 4) if elapsed > 0 else None,
        "utts_per_s": round(steps_done * eff / elapsed, 3) if elapsed > 0 else None,
        "identity": identity,
        "precision": precision,
        "scaler_state": (scaler.state_dict() if scaler is not None else None),
    }


# ---------------------------------------------------------------------------
# Orchestrator helpers (G6)
# ---------------------------------------------------------------------------
def _is_oom(exc) -> bool:
    return ("outofmemory" in type(exc).__name__.lower()
            or "out of memory" in str(exc).lower())


def exit_code_for(exc) -> int:
    if exc is None:
        return 0
    if isinstance(exc, BudgetExceeded):
        return 3
    if isinstance(exc, (TestAccessError, ProtocolViolation, IdentityMismatch)):
        return 4
    if isinstance(exc, FloatingPointError):
        return 5
    if _is_oom(exc):
        return 6
    if isinstance(exc, RouterCollapseError):
        return 7
    return 2


def _failure_payload(exc, out_dir, cfg_sha, failed_unit, budget_total, used):
    return {
        "schema_version": "1.0", "status": "FAILED", "phase": "D1",
        "error_type": type(exc).__name__, "error": str(exc)[:1200],
        "unit": failed_unit, "config_sha256": cfg_sha,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "budget": {"total_seconds": budget_total, "used_seconds": round(used, 4)},
    }


def hardware_info(device) -> dict:
    """Actual hardware the run is executing on (recorded in the report)."""
    import torch

    info = {"device": str(device), "torch": torch.__version__,
            "cuda_version": torch.version.cuda}
    if device == "cuda" and torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["cuda_available"] = True
    else:
        info["device_name"] = "cpu"
        info["cuda_available"] = False
    return info


def effective_precision(precision, device) -> str:
    """Precision that actually takes effect (CPU has no autocast, so fp32)."""
    import torch

    if device == "cuda" and torch.cuda.is_available():
        return precision
    return "fp32" if precision == "fp32" else "fp32(cpu_fallback)"


# ---------------------------------------------------------------------------
# Formal D1 orchestrator: 2 folds x 7 variants
# ---------------------------------------------------------------------------
def run_d1(cfg, cfg_sha, *, dev_folds, manifest, role_ids_fn, model_factory,
           feats_fn, labels_fn, decode_factory, out_dir, device="cpu",
           expected_base_params=None, model_sha="unknown",
           budget_total=D1_T4_SHARD_BUDGET_SECONDS, reserved=None, test_guard=None,
           precision="bf16", soft_stop_at=None, variants=None, log=None):
    """Run the D1 shard (dev folds x selected variants); returns (report, code)."""
    log = log or (lambda *a, **k: None)
    paths = stage_paths(out_dir, "d1")
    paths["root"].mkdir(parents=True, exist_ok=True)
    shared = BudgetLedger(paths["shared_budget"], total_seconds=budget_total)
    used_before = shared.used_seconds
    write_stage_identity(paths, cfg_sha, model_sha, int(cfg["seed"]),
                         precision=precision)
    done = _load_json(paths["done"], {"units": {}})
    done.setdefault("units", {})

    seed = int(cfg["seed"])
    variants = list(variants) if variants is not None else list(cfg["d1"]["variants"])
    report = {
        "schema_version": "1.0", "experiment": "EXP003", "phase": "D1", "mode": "d1",
        "stage": "d1", "version": "v0.3.2", "config_sha256": cfg_sha,
        "protocol": cfg["protocol"], "dev_folds": list(dev_folds),
        "variants": variants, "model_sha256": model_sha,
        "git_commit": code_commit(),
        "precision": {"requested": precision,
                      "effective": effective_precision(precision, device)},
        "hardware": hardware_info(device),
        "best_pt_policy": "retain_all",
        "stage_paths": {k: str(paths[k]) for k in
                        ("root", "shared_budget", "done", "failure", "ckpt")},
        "budget": {"total_seconds": budget_total,
                   "used_seconds_at_start": round(used_before, 4),
                   "remaining_seconds_at_start": round(shared.remaining(), 4)},
        "runs": [], "skipped": [], "status": "RUNNING",
    }

    failed_exc = None
    soft_stop = None
    failed_unit = None
    try:
        for fold_id in dev_folds:
            for variant in variants:
                unit_id = f"{fold_id}|{variant}"
                identity = unit_identity(fold_id, variant, cfg_sha, model_sha, seed,
                                         stage="d1", precision=precision)
                prev = done["units"].get(unit_id)
                if prev is not None:
                    if prev.get("identity") != identity:
                        raise IdentityMismatch(
                            f"{unit_id}: ledger identity {prev.get('identity')} != {identity}")
                    report["skipped"].append(unit_id)
                    log(f"[skip] {unit_id} already complete")
                    continue

                shared.check()
                failed_unit = {"fold_id": fold_id, "variant": variant}
                holder = {}

                def factory(_h=holder, _v=variant):
                    m = model_factory(_v)
                    _h["model"] = m
                    return m

                def decode(ids, _h=holder):
                    return decode_factory(_h["model"])(ids)

                t0 = _now()
                gate = BudgetGate([shared])
                ckpt_dir = paths["ckpt"] / f"{fold_id}_{variant}"
                try:
                    train_ids = role_ids_fn(fold_id, "train")
                    val_ids = role_ids_fn(fold_id, "val")
                    if test_guard is not None:
                        test_guard(fold_id, train_ids)
                        test_guard(fold_id, val_ids)
                    if reserved:
                        assert_no_block2_leak(train_ids, manifest, reserved)
                        assert_no_block2_leak(val_ids, manifest, reserved)
                    meta = train_variant(
                        variant, model_factory=factory, train_ids=train_ids,
                        val_ids=val_ids, manifest=manifest, feats_fn=feats_fn,
                        labels_fn=labels_fn, decode_fn=decode, cfg=cfg,
                        ckpt_dir=ckpt_dir, device=device,
                        expected_base_params=expected_base_params,
                        identity=identity, budget_check=gate.check,
                        precision=precision, soft_stop_at=soft_stop_at)
                finally:
                    shared.charge(_now() - t0)

                # S0-3: verify BEFORE the unit may enter the done ledger
                verify_unit_done(meta, ckpt_dir, [shared], unit_id)
                meta["fold_id"] = fold_id
                report["runs"].append(meta)
                done["units"][unit_id] = {
                    "identity": identity, "fold_id": fold_id, "variant": variant,
                    "best_step": meta["best_step"],
                    "loaded_best_step": meta["loaded_best_step"],
                    "val_ce_loss": meta["val_ce_loss"],
                    "val_patient_macro_wer": meta["val_patient_macro_wer"],
                    "router_collapsed": meta["router_collapsed"],
                    "ckpt_sha256": meta["ckpt_sha256"],
                    "elapsed_s": meta["elapsed_s"],
                    "precision": precision,
                }
                atomic_write_json(paths["done"], done)
                log(f"[run] {unit_id} best_step={meta['best_step']} "
                    f"val_ce={meta['val_ce_loss']:.4f}")
                if soft_stop_at is not None and _now() >= soft_stop_at:
                    raise SoftStopRequested(f"{unit_id}: session soft stop at unit end")
                failed_unit = None
    except Exception as exc:  # noqa: BLE001 - every failure is reported
        if isinstance(exc, SoftStopRequested):
            soft_stop = {"reason": str(exc), "unit": failed_unit}
            report["soft_stop"] = soft_stop
            atomic_write_json(paths["done"], done)      # done ledger stays atomic/consistent
        else:
            failed_exc = exc
            failure = _failure_payload(exc, out_dir, cfg_sha, failed_unit,
                                       budget_total, shared.used_seconds)
            atomic_write_json(paths["failure"], failure)
            report["failure"] = failure

    if failed_exc is not None:
        report["status"] = "FAILED"
    elif soft_stop is not None:
        report["status"] = "PARTIAL_SESSION_STOP"
    else:
        report["status"] = "PASS"
    report["budget"].update({
        "used_seconds": round(shared.used_seconds, 4),
        "remaining_seconds": round(shared.remaining(), 4),
        "charged_seconds": round(shared.used_seconds - used_before, 4),
        "attempts": shared.attempts,
    })
    report["pending_formal_units"] = pending_formal_units(
        out_dir, cfg, dev_folds=dev_folds, variants=variants)
    code = exit_code_for(failed_exc)
    if failed_exc is None and soft_stop is not None:
        code = 0
    return report, code


# ---------------------------------------------------------------------------
# D1-S0 frozen smoke orchestrator: fold_05 x V0-V6, then STOP
# ---------------------------------------------------------------------------
def run_smoke(cfg, cfg_sha, *, manifest, role_ids_fn, model_factory, feats_fn,
              labels_fn, decode_factory, out_dir, device="cpu",
              expected_base_params=None, model_sha="unknown",
              budget_total=D1_BUDGET_SECONDS, reserved=None, test_guard=None,
              precision="bf16", log=None):
    """Frozen D1-S0 smoke: 7 units, hard cap 3600 s, deducts shared D1 budget.

    Stops after V6. Never looks at fold_08 or the formal D1 ledgers.
    """
    from .engine import Interrupted

    log = log or (lambda *a, **k: None)
    scfg = cfg.get("smoke") or {}
    if (scfg.get("fold") != SMOKE_FOLD
            or list(scfg.get("variants", [])) != list(VARIANTS)):
        raise ProtocolViolation("smoke mode is frozen to fold_05 and V0-V6")
    n_train = int(scfg["n_train_utterances"])
    n_val = int(scfg["n_val_utterances"])
    step_cap = int(scfg["optimizer_steps"])
    eval_steps = [int(x) for x in scfg["eval_steps"]]
    smoke_cap = float(scfg["hard_budget_seconds"])
    resume_variant = scfg.get("interrupt_resume_variant")
    seed = int(cfg["seed"])
    if int(scfg.get("seed", -1)) != seed:
        raise ProtocolViolation("smoke seed must equal the global seed 42")

    fold = SMOKE_FOLD
    paths = stage_paths(out_dir, "smoke")
    paths["root"].mkdir(parents=True, exist_ok=True)
    shared = BudgetLedger(paths["shared_budget"], total_seconds=budget_total)
    local = BudgetLedger(paths["budget"], total_seconds=smoke_cap)
    used_before = shared.used_seconds
    write_stage_identity(paths, cfg_sha, model_sha, seed, precision=precision)
    done = _load_json(paths["done"], {"units": {}})
    done.setdefault("units", {})

    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["training"]["max_epochs"] = 1     # 64 utts / 16 = 4 steps exactly

    report = {
        "schema_version": "1.0", "experiment": "EXP003", "phase": "D1",
        "mode": "smoke", "stage": "d1_s0_smoke", "version": "v0.3.2",
        "config_sha256": cfg_sha, "protocol": cfg["protocol"], "fold": fold,
        "seed": seed, "variants": list(VARIANTS), "model_sha256": model_sha,
        "precision": {"requested": precision,
                      "effective": effective_precision(precision, device)},
        "hardware": hardware_info(device),
        "stage_paths": {k: str(paths[k]) for k in
                        ("root", "shared_budget", "budget", "done", "failure", "ckpt")},
        "limits": {"n_train_utterances": n_train, "n_val_utterances": n_val,
                   "optimizer_steps": step_cap, "eval_steps": eval_steps,
                   "hard_budget_seconds": smoke_cap,
                   "interrupt_resume_variant": resume_variant,
                   "stop_after_smoke": True},
        "budget": {"total_seconds": budget_total, "smoke_cap_seconds": smoke_cap,
                   "used_seconds_at_start": round(used_before, 4)},
        "runs": [], "skipped": [], "status": "RUNNING",
    }

    failed_exc = None
    failed_unit = None
    try:
        for variant in VARIANTS:
            unit_id = f"{fold}|{variant}"
            identity = unit_identity(fold, variant, cfg_sha, model_sha, seed,
                                     stage="smoke", precision=precision)
            prev = done["units"].get(unit_id)
            if prev is not None:
                if prev.get("identity") != identity:
                    raise IdentityMismatch(
                        f"{unit_id}: ledger identity {prev.get('identity')} != {identity}")
                report["skipped"].append(unit_id)
                continue

            shared.check()
            local.check()
            failed_unit = {"fold_id": fold, "variant": variant}
            holder = {}

            def factory(_h=holder, _v=variant):
                m = model_factory(_v)
                _h["model"] = m
                return m

            def decode(ids, _h=holder):
                return decode_factory(_h["model"])(ids)

            train_ids = _deterministic_subset(role_ids_fn(fold, "train"), n_train, seed)
            val_ids = _deterministic_subset(role_ids_fn(fold, "val"), n_val, seed)
            if len(train_ids) != n_train or len(val_ids) != n_val:
                raise ProtocolViolation("smoke: utterance pools are too small")
            if test_guard is not None:
                test_guard(fold, train_ids)
                test_guard(fold, val_ids)
            if reserved:
                assert_no_block2_leak(train_ids, manifest, reserved)
                assert_no_block2_leak(val_ids, manifest, reserved)

            ckpt_dir = paths["ckpt"] / variant
            t0 = _now()
            gate = BudgetGate([shared, local])
            resume_info = None
            try:
                if variant == resume_variant:
                    interrupted = False
                    try:
                        train_variant(
                            variant, model_factory=factory, train_ids=train_ids,
                            val_ids=val_ids, manifest=manifest, feats_fn=feats_fn,
                            labels_fn=labels_fn, decode_fn=decode, cfg=smoke_cfg,
                            ckpt_dir=ckpt_dir, device=device, interrupt_after_eval=1,
                            budget_check=gate.check,
                            expected_base_params=expected_base_params,
                            identity=identity, precision=precision)
                    except Interrupted:
                        interrupted = True
                    if not interrupted:
                        raise ProtocolViolation(
                            "smoke: V4 interruption was expected but did not trigger")
                    state = _load_json(ckpt_dir / "state.json", {})
                    resume_info = {"interrupted": True, "resumed": False,
                                   "interrupted_at_step": int(state.get("global_step", -1))}
                    meta = train_variant(
                        variant, model_factory=factory, train_ids=train_ids,
                        val_ids=val_ids, manifest=manifest, feats_fn=feats_fn,
                        labels_fn=labels_fn, decode_fn=decode, cfg=smoke_cfg,
                        ckpt_dir=ckpt_dir, device=device, budget_check=gate.check,
                        expected_base_params=expected_base_params,
                        identity=identity, precision=precision)
                    resume_info["resumed"] = True
                    resume_info["resumed_steps"] = int(meta["steps_this_run"])
                else:
                    meta = train_variant(
                        variant, model_factory=factory, train_ids=train_ids,
                        val_ids=val_ids, manifest=manifest, feats_fn=feats_fn,
                        labels_fn=labels_fn, decode_fn=decode, cfg=smoke_cfg,
                        ckpt_dir=ckpt_dir, device=device, budget_check=gate.check,
                        expected_base_params=expected_base_params,
                        identity=identity, precision=precision)
            finally:
                dt = _now() - t0
                shared.charge(dt)
                local.charge(dt)

            # S0-3: verify BEFORE writing done
            verify_unit_done(meta, ckpt_dir, [shared, local], unit_id)
            if int(meta["final_step"]) != step_cap:
                raise ProtocolViolation(
                    f"smoke {unit_id}: {meta['final_step']} optimizer steps != {step_cap}")
            if int(meta["evaluations"]) != len(eval_steps):
                raise ProtocolViolation(
                    f"smoke {unit_id}: {meta['evaluations']} evaluations != {len(eval_steps)}")
            if variant == resume_variant and not (resume_info or {}).get("resumed"):
                raise ProtocolViolation("smoke: V4 resume was not observed")

            entry = {
                "fold_id": fold, "variant": variant, "n_train": len(train_ids),
                "n_val": len(val_ids), "optimizer_steps": int(meta["final_step"]),
                "evaluations": int(meta["evaluations"]), "eval_steps": eval_steps,
                "best_step": meta["best_step"],
                "loaded_best_step": meta["loaded_best_step"],
                "val_ce_loss": meta["val_ce_loss"],
                "val_patient_macro_wer": meta["val_patient_macro_wer"],
                "val_control_macro_wer": meta["val_control_macro_wer"],
                "router_collapsed": meta["router_collapsed"],
                "router_stats": meta.get("router_stats"),
                "ckpt_sha256": meta["ckpt_sha256"], "best_sha256": meta["best_sha256"],
                "inference_model": meta["inference_model"],
                "interrupt_resume": resume_info,
                "steps_this_run": meta.get("steps_this_run"),
                "peak_gpu_mem_mb": meta.get("peak_gpu_mem_mb"),
                "elapsed_s": round(_now() - t0, 3), "identity": identity,
            }
            report["runs"].append(entry)
            done["units"][unit_id] = {
                "identity": identity, "fold_id": fold, "variant": variant,
                "best_step": meta["best_step"],
                "loaded_best_step": meta["loaded_best_step"],
                "val_ce_loss": meta["val_ce_loss"],
                "router_collapsed": meta["router_collapsed"],
                "ckpt_sha256": meta["ckpt_sha256"],
                "elapsed_s": entry["elapsed_s"],
                "steps": entry["optimizer_steps"],
            }
            atomic_write_json(paths["done"], done)
            log(f"[smoke] {unit_id} steps={entry['optimizer_steps']} "
                f"evals={entry['evaluations']}")
            failed_unit = None
    except Exception as exc:  # noqa: BLE001
        failed_exc = exc
        failure = _failure_payload(exc, out_dir, cfg_sha, failed_unit,
                                   budget_total, shared.used_seconds)
        atomic_write_json(paths["failure"], failure)
        report["failure"] = failure

    report["status"] = "FAILED" if failed_exc is not None else "PASS"
    report["budget"].update({
        "used_seconds": round(shared.used_seconds, 4),
        "remaining_seconds": round(shared.remaining(), 4),
        "charged_seconds": round(shared.used_seconds - used_before, 4),
        "smoke_used_seconds": round(local.used_seconds, 4),
        "smoke_remaining_seconds": round(local.remaining(), 4),
    })
    report["pending_formal_units"] = pending_formal_units(out_dir, cfg)
    report["stops_after_smoke"] = True
    return report, exit_code_for(failed_exc)


# ---------------------------------------------------------------------------
# Production data path (GPU-ready; never touches test or Block-2)
# ---------------------------------------------------------------------------
def generate_hypotheses(model, ids, feats_fn, tok, device,
                        max_new_tokens=PINNED_MAX_NEW_TOKENS, batch=8):
    """Real Whisper greedy decode on the current (restored-best) `model`."""
    import torch

    model.eval()
    out = []
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        with torch.no_grad():
            seq = model.generate(torch.stack([feats_fn(u) for u in chunk]).to(device),
                                 max_new_tokens=int(max_new_tokens),
                                 num_beams=1, do_sample=False)
        out.extend(tok.batch_decode(seq, skip_special_tokens=True))
    return [o.strip() for o in out]


def _build_featuriser(audio_index, manifest, proc):
    import soundfile as sf
    from functools import lru_cache

    @lru_cache(maxsize=512)
    def feats(u):
        rec = manifest[u]
        wav = audio_index[(rec["spk_anon"], rec["block"], rec["prompt_id"])]
        x, sr = sf.read(str(wav), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]
    return feats


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------
def _resolve_inputs(args, deps, cfg, mode):
    if mode == "smoke":
        folds = list(deps.get("dev_folds", [SMOKE_FOLD]))
        if folds != [SMOKE_FOLD]:
            raise ProtocolViolation(
                f"smoke mode is frozen to [{SMOKE_FOLD}] (got {folds})")
        dev_folds = folds
        variants = list(VARIANTS)
    else:
        dev_folds = None
        if args.folds:
            dev_folds = list(args.folds)
        elif deps.get("dev_folds") is not None:
            dev_folds = list(deps["dev_folds"])
        else:
            dev_folds = select_dev_folds(args.fold_csv, seed=int(cfg["d1"]["seed"]))[0]
        dev_folds = list(dev_folds)
        allowed = list(cfg["d1"]["dev_folds"])
        if not dev_folds or any(f not in allowed for f in dev_folds):
            raise ProtocolViolation(
                f"dev folds {dev_folds} must be a non-empty subset of {allowed}")
        variants = deps.get("variants")
        if variants is None and getattr(args, "variants", None):
            variants = [v.strip() for v in str(args.variants).split(",") if v.strip()]
        if variants is None:
            variants = list(cfg["d1"]["variants"])
        variants = list(variants)
        allowed_v = list(cfg["d1"]["variants"])
        if not variants or any(v not in allowed_v for v in variants):
            raise ProtocolViolation(
                f"variants {variants} must be a non-empty subset of {allowed_v}")

    budget_total = float(deps.get("budget_total")
                         if deps.get("budget_total") is not None
                         else (args.budget_seconds if args.budget_seconds is not None
                               else D1_T4_SHARD_BUDGET_SECONDS))
    if budget_total > D1_T4_SHARD_BUDGET_SECONDS:
        raise BudgetExceeded(
            f"budget {budget_total}s exceeds the single-shard T4 cap "
            f"{D1_T4_SHARD_BUDGET_SECONDS}s")

    if "manifest" in deps:
        manifest = deps["manifest"]
        roles = deps.get("fold_roles", {})
        reserved = deps.get("block2_reserved", set())
        role_ids_fn = deps.get("role_ids_fn")
        if role_ids_fn is None:
            role_ids_fn = (lambda fold, role:
                           role_ids(manifest, roles, fold, role, reserved=reserved))
        return dict(
            dev_folds=dev_folds, variants=variants, budget_total=budget_total,
            manifest=manifest,
            roles=roles, reserved=reserved, role_ids_fn=role_ids_fn,
            device=deps.get("device", "cpu"),
            expected_base_params=deps.get("expected_base_params"),
            model_sha=deps.get("model_sha", "simulated-model"),
            model_factory=deps["model_factory"], feats_fn=deps["feats_fn"],
            labels_fn=deps["labels_fn"], decode_factory=deps["decode_factory"])

    import torch
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from .run_loso_exp001 import build_labels

    manifest = load_manifest(args.manifest)
    roles = load_fold_roles(args.fold_csv)
    reserved = load_block2_reserved(cfg)
    role_ids_fn = (lambda fold, role:
                   role_ids(manifest, roles, fold, role, reserved=reserved))
    proc = WhisperProcessor.from_pretrained(args.model_dir, local_files_only=True)
    tok = proc.tokenizer
    roots = args.audio_root or []
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    audio_index = build_audio_index(roots, anon)
    feats_fn = _build_featuriser(audio_index, manifest, proc)
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    def labels_fn(ids):
        seqs = [build_labels(tok, manifest[u].get("word") or "", eot) for u in ids]
        mx = max(len(s) for s in seqs)
        lab = torch.full((len(seqs), mx), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        return lab

    def model_factory(_variant):
        return WhisperForConditionalGeneration.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.float32)

    def decode_factory(model):
        def decode(ids):
            return generate_hypotheses(model, ids, feats_fn, tok,
                                       "cuda" if torch.cuda.is_available() else "cpu")
        return decode

    return dict(
        dev_folds=dev_folds, variants=variants, budget_total=budget_total,
        manifest=manifest,
        roles=roles, reserved=reserved, role_ids_fn=role_ids_fn,
        device="cuda" if torch.cuda.is_available() else "cpu",
        expected_base_params=int(cfg["base_params"]),
        model_sha=model_fingerprint(args.model_dir),
        model_factory=model_factory, feats_fn=feats_fn, labels_fn=labels_fn,
        decode_factory=decode_factory)


def main(argv=None, deps=None) -> int:
    ap = argparse.ArgumentParser(description="EXP003 v0.3.2 D1 entry")
    ap.add_argument("--mode", choices=["d1", "smoke"], default="d1")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"))
    ap.add_argument("--fold-csv", default=str(
        REPO / "experiments/exp_001_baseline/loso_15fold.csv"),
        help="LOSO fold/role table (CSV)")
    ap.add_argument("--folds", nargs="+", default=None,
                    help="D1 shard selection, e.g. --folds fold_05 (subset of fold_05, fold_08)")
    ap.add_argument("--variants", default=None,
                    help="comma separated variant subset, e.g. --variants V0,V1,V2,V6")
    ap.add_argument("--vocab", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--audio-root", action="append", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget-seconds", type=float, default=None,
                    help="override the budget (single-fold T4 cap 252,000 s)")
    ap.add_argument("--precision", choices=list(PRECISIONS), default="bf16",
                    help="training precision: bf16 (lab 3090) / fp16 (T4, GradScaler) / fp32")
    ap.add_argument("--max-session-seconds", type=float,
                    default=DEFAULT_MAX_SESSION_SECONDS,
                    help="soft session stop (Kaggle default 39600 = 11 h); exit code 0")
    args = ap.parse_args(argv)
    deps = deps or {}
    out_dir = Path(args.out_dir or deps.get("out_dir")
                   or (REPO / "experiments/exp_003_innovation" / "d1_run"))
    try:
        cfg, cfg_sha = load_pinned_config(args.config)
        guard_protocol(cfg["protocol"])
        if "cfg_overrides" in deps:
            cfg = copy.deepcopy(cfg)
            for section, values in deps["cfg_overrides"].items():
                cfg.setdefault(section, {}).update(values)

        inp = _resolve_inputs(args, deps, cfg, args.mode)
        guard = (lambda fold_id, ids: assert_no_test_leak(
            ids, inp["manifest"], inp["roles"], fold_id))
        precision = deps.get("precision", args.precision)
        max_session = deps.get("max_session_seconds", args.max_session_seconds)
        soft_stop_at = None if max_session is None else _now() + float(max_session)
        if args.mode == "smoke":
            if list(inp["dev_folds"]) != [SMOKE_FOLD]:
                raise ProtocolViolation("smoke mode is frozen to fold_05")
            report, code = run_smoke(
                cfg, cfg_sha, manifest=inp["manifest"],
                role_ids_fn=inp["role_ids_fn"], model_factory=inp["model_factory"],
                feats_fn=inp["feats_fn"], labels_fn=inp["labels_fn"],
                decode_factory=inp["decode_factory"], out_dir=out_dir,
                device=inp["device"], expected_base_params=inp["expected_base_params"],
                model_sha=inp["model_sha"], budget_total=inp["budget_total"],
                reserved=inp["reserved"], test_guard=guard, precision=precision)
        else:
            report, code = run_d1(
                cfg, cfg_sha, dev_folds=inp["dev_folds"], manifest=inp["manifest"],
                role_ids_fn=inp["role_ids_fn"], model_factory=inp["model_factory"],
                feats_fn=inp["feats_fn"], labels_fn=inp["labels_fn"],
                decode_factory=inp["decode_factory"], out_dir=out_dir,
                device=inp["device"], expected_base_params=inp["expected_base_params"],
                model_sha=inp["model_sha"], budget_total=inp["budget_total"],
                reserved=inp["reserved"], test_guard=guard,
                precision=precision, soft_stop_at=soft_stop_at,
                variants=inp["variants"])
        if args.out:
            atomic_write_json(Path(args.out), report)
        print(json.dumps({"mode": args.mode, "status": report["status"],
                          "runs": len(report["runs"]),
                          "skipped": len(report["skipped"]),
                          "exit_code": code}, indent=2))
        return code
    except Exception as exc:  # noqa: BLE001
        stage = "smoke" if args.mode == "smoke" else "d1"
        failure = {
            "schema_version": "1.0", "status": "FAILED", "phase": "D1",
            "error_type": type(exc).__name__, "error": str(exc)[:1200],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            atomic_write_json(stage_paths(out_dir, stage)["failure"], failure)
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps(failure, indent=2))
        return exit_code_for(exc)


if __name__ == "__main__":
    raise SystemExit(main())
