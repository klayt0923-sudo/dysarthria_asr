"""EXP003 v0.3 — D1 internal development-screening runner (train/val only).

v0.3 hardens the entry point only; ``src/models/exp003_adapters.py`` is unchanged.

G1  cumulative GPU-hour budget persisted atomically across sessions
    (default 45 GPU-h = 162,000 s; failed/interrupted attempts are charged too).
G2  router-collapse criteria separated for Sparse (V3/V4: max expert load AND
    max mean probs) and Dense (V5: max mean gate probability only, load is 1.0
    by construction), plus router statistics over the full validation set.
G3  train/inference tensors share one device; real Whisper ``generate`` runs on
    the restored ``best.pt``.
G4  fixed seed, base-model sha256, parameter-count check, checkpoint identity,
    and idempotent skipping of finished units after a restart.
G5  Block-2 reserved recordings are on the hard-isolation list: any that enters
    train/val raises immediately.
G6  exceptions return a non-zero exit code, NaN/Inf/OOM are detected, a failure
    report is written atomically, and peak GPU memory / throughput are recorded.

Reused from EXP001: ``engine.Engine`` (0.5-epoch snapshots, atomic replace,
forced ``best.pt`` restore, early stopping on the pure val CE loss),
``accum_micro_batches`` (non-empty gradient accumulation) and the fp32
token-weighted validation loss / C0-4 control diagnostics.
"""

from __future__ import annotations

import argparse
import contextlib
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
PINNED_CONFIG_SHA256 = "17f9e2c95f82b54ddc08db603a602b19ed2052b5322fc5951701ccd51ef9bbaa"
PINNED_MAX_NEW_TOKENS = 64
PROTOCOL_ID = "loso_15fold_v1_1"
ALLOWED_ROLES = ("train", "val")
FORBIDDEN_ROLES = ("test",)
FORBIDDEN_PROTOCOLS = ("block2_ctest_pbdsr2024",)
D1_GPU_HOURS_CAP = 45.0
D1_BUDGET_SECONDS = 45.0 * 3600.0          # 162,000 s
BALANCE_LAMBDA = 0.01


class TestAccessError(RuntimeError):
    """Anything that tries to reach the outer test split, Block-2 or its recordings."""


class BudgetExceeded(RuntimeError):
    """The cumulative D1 GPU-hour cap was exceeded."""


class ProtocolViolation(RuntimeError):
    """A protocol / isolation invariant was broken."""


class IdentityMismatch(ProtocolViolation):
    """A checkpoint or ledger entry belongs to a different run identity."""


class RouterCollapseError(RuntimeError):
    """The router collapsed (variant-specific criterion)."""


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


def unit_identity(fold_id, variant, cfg_sha, model_sha, seed) -> str:
    raw = f"{fold_id}|{variant}|cfg={cfg_sha[:16]}|model={model_sha[:16]}|seed={int(seed)}"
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
    print(f"[config] {p.name} sha256={digest[:16]}… variants={cfg['d1']['variants']}")
    return cfg, digest


# ---------------------------------------------------------------------------
# Budget ledger (G1)
# ---------------------------------------------------------------------------
class BudgetLedger:
    """Cumulative GPU-hour budget persisted atomically across sessions.

    ``used_seconds`` includes failed and interrupted attempts: the caller wraps
    every attempt in ``try/finally: ledger.charge(time.time() - t0)``.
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
                f"D1 budget exhausted: used {self.used_seconds:.1f}s of "
                f"{self.total_seconds:.0f}s")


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

    On loso_15fold.csv there are 26 fold pairs that cover all four bands
    (mild/moderate/severe/profound); the seed=42 shuffle tie-break selects
    fold_05 (profound + mild) and fold_08 (severe + moderate).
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
    concentrated gate probability. A router with (near-)uniform probabilities
    whose top-2 tie-break happens to pick the same indices is not a probability
    collapse — the balance loss still has a gradient there and the routing can
    diversify — so load alone would false-positive at random initialisation.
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
                          chunk: int = 8):
    """Router statistics over the **full** validation id list (every chunk)."""
    import torch

    if module_b is None or not val_ids:
        return None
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
                  expected_base_params=None, identity=None):
    """Train one variant on one dev fold and infer from its restored best.pt."""
    import torch
    from src.eval import dsr_metrics as M
    from src.models.exp003_adapters import inject_variant
    from .engine import Engine, Interrupted
    from .run_loso_exp001 import (_chunk_loss, accum_micro_batches,
                                  evaluate_validation, lr_scale)

    log = log or (lambda *a, **k: None)
    train_cfg = cfg["training"]
    seed = int(cfg["seed"])
    t0 = time.time()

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

    def _labels(ids):
        # G3: labels always on the same device as the inputs
        return labels_fn(ids).to(device)

    def _budget_check():
        if budget_seconds is not None and (time.time() - t0) > budget_seconds:
            raise BudgetExceeded(
                f"variant {variant}: exceeded {budget_seconds}s budget")

    def train_step(batch):
        _budget_check()
        model.train()
        opt.zero_grad(set_to_none=True)
        micro = accum_micro_batches(batch, accum)
        total = 0.0
        for sub in micro:
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if device == "cuda" else contextlib.nullcontext())
            with ctx:
                out = model(input_features=torch.stack([feats_fn(u) for u in sub]).to(device),
                            labels=_labels(sub))
                loss = out.loss
            total_loss = loss
            if lambda_bal > 0.0 and module_b is not None:
                total_loss = loss + lambda_bal * module_b.balance_loss()
            (total_loss / len(micro)).backward()
            total += float(total_loss.detach().item()) / len(micro)
        torch.nn.utils.clip_grad_norm_(params, float(train_cfg["max_grad_norm"]))
        if not math.isfinite(total):
            raise FloatingPointError(f"{variant}: non-finite training loss {total}")
        return total

    def macro_wer_fn(ids):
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
        _budget_check()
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
                    device=device)
    if (ckpt_dir / "ckpt.pt").exists():
        engine.load(ckpt_dir)
    start_step = int(engine.state.global_step)
    order = list(train_ids)
    random.Random(seed).shuffle(order)
    if interrupt_after_eval is not None:
        def _hook(i, _e):
            if i == interrupt_after_eval:
                raise Interrupted("simulated interruption")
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
                                  module_b) if module_b is not None else None
    threshold = float(cfg["d1"]["abort"]["collapse_max_expert_load"])
    collapsed = router_is_collapsed(variant, stats, threshold) \
        if module_b is not None else None

    elapsed = time.time() - t0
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
    }


# ---------------------------------------------------------------------------
# Orchestrator: budget + done-ledger idempotency + failure report (G1/G4/G6)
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


def run_d1(cfg, cfg_sha, *, dev_folds, manifest, role_ids_fn, model_factory,
           feats_fn, labels_fn, decode_factory, out_dir, device="cpu",
           expected_base_params=None, model_sha="unknown",
           budget_total=D1_BUDGET_SECONDS, reserved=None, test_guard=None, log=None):
    """Run the 2-fold x 7-variant D1 screen; returns (report, exit_code)."""
    log = log or (lambda *a, **k: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledgers = (cfg.get("d1") or {}).get("ledgers") or {}
    clock = BudgetLedger(out_dir / ledgers.get("budget_file", "d1_budget.json"),
                         total_seconds=budget_total)
    done_path = out_dir / ledgers.get("done_file", "d1_done.json")
    failure_path = out_dir / ledgers.get("failure_file", "d1_failure.json")
    done = _load_json(done_path, {"units": {}})
    done.setdefault("units", {})

    seed = int(cfg["seed"])
    report = {
        "schema_version": "1.0", "experiment": "EXP003", "phase": "D1", "version": "v0.3",
        "config_sha256": cfg_sha, "protocol": cfg["protocol"],
        "dev_folds": list(dev_folds), "variants": list(cfg["d1"]["variants"]),
        "model_sha256": model_sha,
        "budget": {"total_seconds": budget_total,
                   "used_seconds_at_start": round(clock.used_seconds, 4),
                   "remaining_seconds_at_start": round(clock.remaining(), 4)},
        "runs": [], "skipped": [], "status": "RUNNING",
    }

    failed_exc = None
    failed_unit = None
    try:
        for fold_id in dev_folds:
            for variant in cfg["d1"]["variants"]:
                unit_id = f"{fold_id}|{variant}"
                identity = unit_identity(fold_id, variant, cfg_sha, model_sha, seed)
                prev = done["units"].get(unit_id)
                if prev is not None:
                    if prev.get("identity") != identity:
                        raise IdentityMismatch(
                            f"{unit_id}: ledger identity {prev.get('identity')} != {identity}")
                    report["skipped"].append(unit_id)
                    log(f"[skip] {unit_id} already complete")
                    continue

                clock.check()
                failed_unit = {"fold_id": fold_id, "variant": variant}
                t0 = time.time()
                holder = {}

                def factory(_h=holder, _v=variant):
                    m = model_factory(_v)
                    _h["model"] = m
                    return m

                def decode(ids, _h=holder):
                    return decode_factory(_h["model"])(ids)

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
                        ckpt_dir=out_dir / "ckpt" / f"{fold_id}_{variant}",
                        device=device, budget_seconds=clock.remaining(),
                        expected_base_params=expected_base_params, identity=identity)
                finally:
                    clock.charge(time.time() - t0)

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
                }
                atomic_write_json(done_path, done)
                log(f"[run] {unit_id} best_step={meta['best_step']} "
                    f"val_ce={meta['val_ce_loss']:.4f}")
                if meta.get("router_collapsed"):
                    raise RouterCollapseError(f"{unit_id}: router collapse")
                failed_unit = None
    except Exception as exc:  # noqa: BLE001 - every failure is reported
        failed_exc = exc
        failure = {
            "schema_version": "1.0", "status": "FAILED", "phase": "D1",
            "error_type": type(exc).__name__, "error": str(exc)[:1200],
            "unit": failed_unit, "config_sha256": cfg_sha,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "budget": {"total_seconds": budget_total,
                       "used_seconds": round(clock.used_seconds, 4)},
        }
        atomic_write_json(failure_path, failure)
        report["failure"] = failure

    report["status"] = "FAILED" if failed_exc is not None else "PASS"
    report["budget"]["used_seconds"] = round(clock.used_seconds, 4)
    report["budget"]["remaining_seconds"] = round(clock.remaining(), 4)
    report["budget"]["attempts"] = clock.attempts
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


def main(argv=None, deps=None) -> int:
    ap = argparse.ArgumentParser(description="EXP003 v0.3 D1 development screen")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"))
    ap.add_argument("--folds", default=str(
        REPO / "experiments/exp_001_baseline/loso_15fold.csv"))
    ap.add_argument("--vocab", default=str(
        REPO / "experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--audio-root", action="append", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget-seconds", type=float, default=None,
                    help="override the D1 budget (must not exceed 162,000 s)")
    args = ap.parse_args(argv)
    deps = deps or {}

    out_dir = Path(args.out_dir or deps.get("out_dir")
                   or (REPO / "experiments/exp_003_innovation" / "d1_run"))
    try:
        cfg, cfg_sha = load_pinned_config(args.config)
        guard_protocol(cfg["protocol"])
        if "cfg_overrides" in deps:
            import copy
            cfg = copy.deepcopy(cfg)
            for section, values in deps["cfg_overrides"].items():
                cfg.setdefault(section, {}).update(values)

        dev_folds = deps.get("dev_folds")
        if dev_folds is None:
            dev_folds = select_dev_folds(args.folds, seed=int(cfg["d1"]["seed"]))[0]
        dev_folds = list(dev_folds)
        if dev_folds != list(cfg["d1"]["dev_folds"]):
            raise ProtocolViolation(
                f"dev folds {dev_folds} != config {cfg['d1']['dev_folds']}")

        budget_total = float(deps.get("budget_total")
                             if deps.get("budget_total") is not None
                             else (args.budget_seconds if args.budget_seconds is not None
                                   else D1_BUDGET_SECONDS))
        if budget_total > D1_BUDGET_SECONDS:
            raise BudgetExceeded(
                f"budget {budget_total}s exceeds the 45 GPU-h cap {D1_BUDGET_SECONDS}s")

        if "manifest" in deps:
            manifest = deps["manifest"]
            roles = deps.get("fold_roles", {})
            reserved = deps.get("block2_reserved", set())
            role_ids_fn = deps.get("role_ids_fn")
            if role_ids_fn is None:
                role_ids_fn = (lambda fold, role:
                               role_ids(manifest, roles, fold, role, reserved=reserved))
            device = deps.get("device", "cpu")
            expected_base_params = deps.get("expected_base_params")
            model_sha = deps.get("model_sha", "simulated-model")
            model_factory = deps["model_factory"]
            feats_fn = deps["feats_fn"]
            labels_fn = deps["labels_fn"]
            decode_factory = deps["decode_factory"]
        else:
            import torch
            from src.audits.common import build_speaker_map, load_salt
            from src.exp.gate_b_smoke import build_audio_index
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            from .run_loso_exp001 import build_labels

            manifest = load_manifest(args.manifest)
            roles = load_fold_roles(args.folds)
            reserved = load_block2_reserved(cfg)
            role_ids_fn = (lambda fold, role:
                           role_ids(manifest, roles, fold, role, reserved=reserved))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            expected_base_params = int(cfg["base_params"])
            model_sha = model_fingerprint(args.model_dir)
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
                    return generate_hypotheses(model, ids, feats_fn, tok, device)
                return decode

        report, code = run_d1(
            cfg, cfg_sha, dev_folds=dev_folds, manifest=manifest,
            role_ids_fn=role_ids_fn, model_factory=model_factory, feats_fn=feats_fn,
            labels_fn=labels_fn, decode_factory=decode_factory, out_dir=out_dir,
            device=device, expected_base_params=expected_base_params,
            model_sha=model_sha, budget_total=budget_total, reserved=reserved,
            test_guard=lambda fold_id, ids: assert_no_test_leak(
                ids, manifest, roles, fold_id))
        if args.out:
            atomic_write_json(Path(args.out), report)
        print(json.dumps({"status": report["status"], "runs": len(report["runs"]),
                          "skipped": len(report["skipped"]),
                          "exit_code": code}, indent=2))
        return code
    except Exception as exc:  # noqa: BLE001
        failure = {"schema_version": "1.0", "status": "FAILED", "phase": "D1",
                   "error_type": type(exc).__name__, "error": str(exc)[:1200],
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            atomic_write_json(out_dir / "d1_failure.json", failure)
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps(failure, indent=2))
        return exit_code_for(exc)


if __name__ == "__main__":
    raise SystemExit(main())
