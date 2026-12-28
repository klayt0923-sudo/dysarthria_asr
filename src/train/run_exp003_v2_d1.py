"""EXP003 v2.0.1 formal D1-v2 production entry (new file; v0.x untouched).

R2 production entry with `--mode d1` and `--mode smoke` strictly separated
(smoke NEVER auto-enters formal training).  Real UASpeech M5 audio path,
whitelist SHA256 verification before opening audio, fixed folds/variants/seed,
L40S bf16 autocast + FP32 master weights, FP32 validation + generate(64),
0.5-epoch eval, atomic checkpoints, patience=4 pure-val-CE selection,
strict best.pt restore, M3 A/B/C/D interventions, failure/completion/budget
ledgers with hard 108,000 s (30 GPU-h) cap and idempotent skip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402

import package_dataset_v2 as PKG  # noqa: E402
from src.models.exp003_v2_adapters import detect_router_collapse  # noqa: E402
from src.models import exp003_loc_probes as LOC  # noqa: E402
from src.models import exp003_wallbreakers as WB  # noqa: E402
from src.train import run_exp003_v2 as V2  # noqa: E402
from src.train.engine_v2 import (EngineV2, Interrupted, NonFiniteGradError,  # noqa: E402
                                 NonFiniteLossError, ScalerOverflowAbort)

CONFIG_PATH = REPO / "experiments/exp_003_innovation/exp003_v201_config.yaml"
PINNED_CONFIG_SHA256 = "1a09b5e4121cdb1813845a1c75d0f103080b3aea52b7c1afc4011cc432edb411"
PLAN_FOLDS = ("fold_05", "fold_08")
PLAN_VARIANTS = ("V0", "V1", "M1", "M2", "M3", "M4")
SUPPORTED_VARIANTS = PLAN_VARIANTS + ("P1", "F1", "F3", "X1",
                                     "X1_F1", "X2_F1", "X1_F3",
                                     "S4_C8", "S8_C12", "S12_C4",
                                     "B3_d1", "FT_EncOnly",
                                     "FT_DecOnly", "V1_r32", "V1_p8",
                                     "W1", "W2", "W3", "W2_core",
                                     "W2_no_dora", "W2_no_pissa",
                                     "W2_no_proj", "W2_no_conv_ln")
PFGA_EXPECTED_TRAINABLE = 3186852
PROBE_EXPECTED_TRAINABLE = {"F1": 3282432, "F3": 3467520, "X1": 3244032,
                            "X1_F1": 3282432, "X2_F1": 3282432,
                            "X1_F3": 3467520,
                            "S4_C8": 3096576, "S8_C12": 3391488,
                            "S12_C4": 3244032}
PROBE_VARIANTS = ("F1", "F3", "X1", "X1_F1", "X2_F1", "X1_F3",
                  "S4_C8", "S8_C12", "S12_C4")
LOC_EXPECTED_TRAINABLE = dict(LOC.EXPECTED_TRAINABLE_LOC)
LOC_VARIANTS = tuple(LOC.LOC_PROBE_VARIANTS)
WB_EXPECTED_TRAINABLE = dict(WB.EXPECTED_TRAINABLE_WB)
WB_VARIANTS = tuple(WB.WALLBREAKER_VARIANTS)
BUDGET_CAP_SECONDS = 108000.0
MAX_NEW_TOKENS = 64
SEED = 42
BASE_MODEL_SHA = "6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066"
EFFECTIVE_BATCH = 16
WHITELIST_EXPECTED = {"fold_05": {"train": 11695, "val": 2040},
                      "fold_08": {"train": 11695, "val": 2040}}
SHUFFLE_POLICY = "deterministic_per_seed_epoch_v1"
CODE_FILES = (
    "src/models/exp003_pfga.py", "src/models/exp003_probes.py",
    "src/models/exp003_loc_probes.py",
    "src/models/exp003_wallbreakers.py",
    "src/models/exp003_v2_adapters.py",
    "src/train/engine_v2.py",
    "src/train/run_exp003_v2.py", "src/train/run_exp003_v2_d1.py",
    "scripts/package_dataset_v2.py",
    "experiments/exp_003_innovation/exp003_v201_config.yaml",
)


class EntryError(RuntimeError):
    pass


class LedgerError(EntryError):
    pass


class BudgetExceededError(EntryError):
    pass


class SessionSoftStop(RuntimeError):
    """--max-session-seconds soft stop: checkpoint saved, exit code 0."""
    def __init__(self, elapsed, saved_steps, total_steps):
        super().__init__(f"session soft stop at saved_steps={saved_steps}/{total_steps} "
                         f"elapsed={elapsed:.1f}s")
        self.elapsed = float(elapsed)
        self.saved_steps = int(saved_steps)
        self.total_steps = int(total_steps)


class CollapseAbort(RuntimeError):
    def __init__(self, variant, detail):
        super().__init__(f"RouterCollapseAbort {variant}: {detail}")
        self.variant = variant
        self.detail = detail


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def code_digest() -> str:
    h = hashlib.sha256()
    for rel in sorted(CODE_FILES):
        p = REPO / rel
        h.update(rel.encode())
        if p.exists():
            h.update(sha256_file(p).encode())
    return h.hexdigest()


def _atomic_text(path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _atomic_json(path, payload) -> None:
    _atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _append_jsonl_atomic(path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    old.append(json.dumps(record, ensure_ascii=False))
    _atomic_text(p, "\n".join(old) + "\n")


def load_pinned_config(path=None) -> tuple:
    import yaml

    p = Path(path).resolve() if path else CONFIG_PATH.resolve()
    if p != CONFIG_PATH.resolve():
        raise EntryError("only the frozen v2.0.1 config is accepted")
    digest = sha256_file(p)
    if digest != PINNED_CONFIG_SHA256:
        raise EntryError(f"v2.0.1 config sha256 mismatch: {digest} != {PINNED_CONFIG_SHA256}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    required = {
        "version": "v2.0.1", "device": "r10_L40S", "precision": "bf16",
        "master_weights": "fp32", "validation_precision": "fp32", "seed": 42,
        "micro_batch": 4, "grad_accum": 4, "effective_batch": 16,
        "learning_rate": 0.0001, "weight_decay": 0.01, "max_epochs": 10,
        "warmup_fraction": 0.10, "early_stopping_patience": 4,
        "eval_every_epochs": 0.5, "max_new_tokens": 64,
        "selection_metric": "val_ce_loss", "keep_best_checkpoint": True,
        "d1_v2_units": 12, "d1_v2_budget_gpu_hours": 30, "budget_seconds": 108000,
    }
    for k, want in required.items():
        got = cfg.get(k)
        if isinstance(want, float):
            if got is None or abs(float(got) - want) > 1e-12:
                raise EntryError(f"config {k}={got!r} != frozen {want!r}")
        elif got != want:
            raise EntryError(f"config {k}={got!r} != frozen {want!r}")
    if tuple(cfg.get("d1_v2_folds", [])) != PLAN_FOLDS:
        raise EntryError("folds drift")
    if tuple(cfg.get("d1_v2_variants", [])) != PLAN_VARIANTS:
        raise EntryError("variants drift")
    for k in [f"D2-{i}" for i in range(1, 10)] + [f"E2-{i}" for i in range(1, 10)]:
        if k not in cfg.get("d2_gates", {}) and k not in cfg.get("e2_gates", {}):
            raise EntryError(f"missing gate {k}")
    return cfg, digest


def exit_code_for_summary(summary: dict) -> int:
    if summary.get("status") == "COMPLETED":
        return 0
    if summary.get("stopped_reason") == "session_soft_stop":
        return 0  # soft stop: checkpoint kept, rerun with --resume
    return 2


def mode_plan(mode: str) -> list:
    """Smoke mode is strictly isolated: it can NEVER fall through to D1."""
    if mode == "smoke":
        return ["smoke_only"]
    if mode == "d1":
        return ["d1_plan"]
    raise ValueError(f"unknown mode {mode!r}")


def init_rng(seed: int) -> None:
    import numpy as np

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def patience_for_variant(variant: str, cfg: dict) -> int:
    """V1_p8 relaxes patience 4 -> 8; W1/W2/W3 use patience=6."""
    if str(variant) in WB_VARIANTS:
        return 6
    if str(variant) == "V1_p8":
        return 8
    return int(cfg["early_stopping_patience"])


def build_unit_model(model_dir, variant: str, seed: int = SEED, device: str = "cpu"):
    """Model builder dispatch: loc probes, P1, probes, or frozen V0/V1/M1-M4 paths."""
    raw_variant = str(variant)
    loc_v = LOC.canonical_variant(raw_variant)
    if loc_v is not None:
        from transformers import WhisperForConditionalGeneration
        base = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float32)
        LOC.inject_loc_probe(base, loc_v, seed=seed)
        LOC.assert_expected_loc_params(base, loc_v)
        base.to(device)
        return base
    wb_v = WB.canonical_variant(raw_variant)
    if wb_v is not None:
        from transformers import WhisperForConditionalGeneration
        base = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float32)
        WB.inject_wallbreaker(base, wb_v, seed=seed)
        WB.assert_expected_wallbreaker_params(base, wb_v)
        base.to(device)
        return base
    variant = raw_variant.upper()
    if variant == "P1":
        from transformers import WhisperForConditionalGeneration
        from src.models import exp003_pfga as PFGA
        base = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float32)
        PFGA.inject_pfga(base, seed=seed)
        PFGA.assert_expected_pfga_params(base)
        base.to(device)
        return base
    if variant in PROBE_VARIANTS:
        from transformers import WhisperForConditionalGeneration
        from src.models import exp003_probes as PROBES
        base = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float32)
        PROBES.inject_probe(base, variant, seed=seed)
        PROBES.assert_expected_probe_params(base, variant)
        base.to(device)
        return base
    return V2.build_v2_model(model_dir, variant, seed=seed, device=device)


# ---------------------------------------------------------------------------
# ledgers (completion / failure / budget)
# ---------------------------------------------------------------------------
def _safe_unit(unit_id: str) -> str:
    return unit_id.replace("|", "__")


class D1Ledgers:
    def __init__(self, out_dir, budget_cap_seconds: float = BUDGET_CAP_SECONDS):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.completion_path = self.out / "completion_ledger.jsonl"
        self.failure_path = self.out / "failure_ledger.jsonl"
        self.budget_path = self.out / "budget_ledger.json"
        self.completed = {}
        if self.completion_path.exists():
            for line in self.completion_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = rec.get("unit_id")
                if not uid:
                    raise LedgerError("completion ledger record missing unit_id")
                if uid in self.completed:
                    raise LedgerError(f"duplicate completion record for {uid}")
                self.completed[uid] = rec
        if self.budget_path.exists():
            self.budget = json.loads(self.budget_path.read_text(encoding="utf-8"))
            if abs(float(self.budget.get("cap_seconds", -1)) - float(budget_cap_seconds)) > 1e-9:
                raise LedgerError("budget cap mismatch vs existing budget ledger")
        else:
            self.budget = {"charged_seconds": 0.0, "cap_seconds": float(budget_cap_seconds),
                           "overrun": False, "history": []}
            _atomic_json(self.budget_path, self.budget)
        self.failures = []
        if self.failure_path.exists():
            for line in self.failure_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.failures.append(json.loads(line))

    def is_done(self, unit_id: str) -> bool:
        return unit_id in self.completed

    def remaining(self) -> float:
        return float(self.budget["cap_seconds"]) - float(self.budget["charged_seconds"])

    def charge(self, seconds: float) -> float:
        seconds = max(0.0, float(seconds))
        raw = float(self.budget["charged_seconds"]) + seconds
        cap = float(self.budget["cap_seconds"])
        entry = {"seconds": round(seconds, 3), "charged_total_raw": round(raw, 3),
                 "time": time.time()}
        if raw > cap + 1e-9:
            self.budget["charged_seconds"] = cap
            self.budget["overrun"] = True
            entry["exceeded"] = True
            self.budget["history"].append(entry)
            _atomic_json(self.budget_path, self.budget)
            raise BudgetExceededError(
                f"budget hard cap exceeded: raw={raw:.3f}s cap={cap:.3f}s")
        self.budget["charged_seconds"] = raw
        self.budget["history"].append(entry)
        _atomic_json(self.budget_path, self.budget)
        return raw

    def record_completion(self, unit_id: str, record: dict) -> dict:
        rec = dict(record)
        rec["unit_id"] = unit_id
        marker = self.out / "units" / _safe_unit(unit_id) / "done.json"
        _atomic_json(marker, {"unit_id": unit_id, "record": rec})
        rec["done_path"] = str(marker)
        _append_jsonl_atomic(self.completion_path, rec)
        self.completed[unit_id] = rec
        return rec

    def record_failure(self, unit_id: str, record: dict) -> dict:
        rec = dict(record)
        rec["unit_id"] = unit_id
        rec["time"] = time.time()
        _append_jsonl_atomic(self.failure_path, rec)
        self.failures.append(rec)
        return rec


# ---------------------------------------------------------------------------
# R2/R3 audited data access
# ---------------------------------------------------------------------------
def precheck_utterance(utt_id: str, row: dict, manifest: dict, fold_roles: dict,
                       fold: str, reserved: set | None = None) -> bool:
    """R2/R3: verify one utterance against the authority tables BEFORE audio."""
    if manifest is None or fold_roles is None:
        raise PKG.PackError("authoritative manifest and fold_roles required")
    src = manifest.get(utt_id)
    if src is None:
        raise PKG.PackError(f"utt_id {utt_id!r} not in manifest")
    if not PKG._is_m5(src):
        raise PKG.PackError(f"utt_id {utt_id!r} is not M5")
    role = (fold_roles.get(fold) or {}).get(row.get("spk_anon"))
    if role not in ("train", "val") or role != row.get("role"):
        raise PKG.PackError(
            f"utt_id {utt_id!r} role {row.get('role')!r} != fold-role {role!r}")
    if row.get("block") not in PKG.ALLOWED_BLOCKS:
        raise PKG.PackError(f"utt_id {utt_id!r} block {row.get('block')!r} not allowed")
    if reserved and (row.get("spk_anon"), row.get("block")) in reserved:
        raise PKG.PackError(f"utt_id {utt_id!r} is Block-2 reserved")
    for fld in ("spk_anon", "block", "prompt_id"):
        if str(row.get(fld)) != str(src.get(fld)):
            raise PKG.PackError(f"utt_id {utt_id!r} {fld} mismatch vs manifest")
    return True


class AuditedAudioView:
    """Whitelist gate executed for EVERY utterance before audio is opened."""

    def __init__(self, bundle: dict, manifest: dict, fold_roles: dict, fold: str,
                 reserved: set | None, base_feats, base_samples, checks: dict | None = None):
        self.rows = {r["utt_id"]: r for r in bundle["rows"]}
        self.manifest = manifest
        self.fold_roles = fold_roles
        self.fold = fold
        self.reserved = reserved
        self.base_feats = base_feats
        self.base_samples = base_samples
        self.checks = checks if checks is not None else {"prechecked": 0, "rejected": 0}

    def _precheck(self, utt_id: str) -> None:
        row = self.rows.get(utt_id)
        if row is None:
            self.checks["rejected"] += 1
            raise PKG.PackError(f"utt_id {utt_id!r} not in whitelist bundle")
        precheck_utterance(utt_id, row, self.manifest, self.fold_roles, self.fold,
                           self.reserved)
        self.checks["prechecked"] += 1

    def features(self, utt_id: str):
        self._precheck(utt_id)
        return self.base_feats(utt_id)

    def sample_count(self, utt_id: str) -> int:
        self._precheck(utt_id)
        return int(self.base_samples(utt_id))


# ---------------------------------------------------------------------------
# final validation + report writer (never throws away training on collapse)
# ---------------------------------------------------------------------------
def _align_counts_sdi(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0, 0, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            v = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            d = prev[j] + 1
            ins = row[j - 1] + 1
            row[j] = v if (v <= d and v <= ins) else (d if d <= ins else ins)
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
                0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, D, I


def _char_edits_simple(a, b):
    a = a.replace(" ", "")
    b = b.replace(" ", "")
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]


def cohort_diagnostics(model, val_items, tok, device: str, final_ev: dict,
                       generate_batch: int = 8) -> dict:
    """Extra per-cohort diagnostics (never used for best.pt selection)."""
    import torch
    from src.eval import dsr_metrics as M
    from src.models.exp003_v2_adapters import (v2_forward,
                                               valid_frame_mask_from_samples)
    was_training = model.training
    model.eval()
    try:
        ce = {}
        with torch.no_grad():
            for coh in ("dysarthric", "control"):
                sub = [it for it in val_items if it.get("cohort") == coh]
                if not sub:
                    ce[coh] = None
                    continue
                tot, ntok = 0.0, 0
                for i in range(0, len(sub), generate_batch):
                    batch = sub[i:i + generate_batch]
                    feats = torch.stack([it["features"] for it in batch]).to(device)
                    labs = V2._pad_labels([it["labels"] for it in batch]).to(device)
                    mask = valid_frame_mask_from_samples(
                        [it["sample_count"] for it in batch], V2.ENCODER_FRAMES).to(device)
                    with v2_forward(valid_mask=mask):
                        out = model(input_features=feats, labels=labs)
                    n = int((labs != -100).sum().item())
                    tot += float(out.loss.item()) * n
                    ntok += max(n, 1)
                ce[coh] = round(tot / max(ntok, 1), 6)
        hyps = {}
        with torch.no_grad():
            for i in range(0, len(val_items), generate_batch):
                batch = val_items[i:i + generate_batch]
                feats = torch.stack([it["features"] for it in batch]).to(device)
                mask = valid_frame_mask_from_samples(
                    [it["sample_count"] for it in batch], V2.ENCODER_FRAMES).to(device)
                with v2_forward(valid_mask=mask):
                    seq = model.generate(feats, max_new_tokens=MAX_NEW_TOKENS,
                                         num_beams=1, do_sample=False)
                texts = tok.batch_decode(seq, skip_special_tokens=True)
                for it, t in zip(batch, texts):
                    hyps[it["utt_id"]] = str(t).strip()
        rows = []
        for it in val_items:
            ref_n = M.dsr_normalize(it["ref_text"])
            hyp_n = M.dsr_normalize(hyps.get(it["utt_id"], ""))
            ref, hyp = ref_n.split(), hyp_n.split()
            S, D, I = _align_counts_sdi(ref, hyp)
            rows.append({"spk": it["speaker"], "cohort": it["cohort"],
                         "ref_words": len(ref), "ref_chars": len(ref_n.replace(" ", "")),
                         "char_edits": _char_edits_simple(ref_n, hyp_n),
                         "S": S, "D": D, "I": I})
        pat_rows = [r for r in rows if r["cohort"] == "dysarthric"]
        by_spk = {}
        for r in pat_rows:
            b = by_spk.setdefault(r["spk"], [0, 0])
            b[0] += r["S"] + r["D"] + r["I"]
            b[1] += r["ref_words"]
        pat_wer = (sum(v[0] / max(v[1], 1) for v in by_spk.values()) / len(by_spk)
                   if by_spk else None)
        rw = sum(r["ref_words"] for r in pat_rows)
        rc = sum(r["ref_chars"] for r in pat_rows)
        pat_S = sum(r["S"] for r in pat_rows)
        pat_I = sum(r["I"] for r in pat_rows)
        pat_ce = sum(r["char_edits"] for r in pat_rows)
        return {
            "val_patient_ce": ce.get("dysarthric"),
            "val_control_ce": ce.get("control"),
            "val_patient_wer_delta0": round(float(pat_wer), 6) if pat_wer is not None else None,
            "val_patient_S_pp": round(100.0 * pat_S / max(rw, 1), 4),
            "val_patient_I_pp": round(100.0 * pat_I / max(rw, 1), 4),
            "val_patient_cer": round(pat_ce / max(rc, 1), 6),
        }
    finally:
        model.train(was_training)


def finalize_and_write_report(model, variant: str, val_items, tok, device: str,
                              unit_dir, base_report: dict,
                              max_session_seconds: float | None = None,
                              t0: float | None = None):
    """Full FP32 validation (generate 64) + interventions, detect collapse, then
    ALWAYS write d1_report.json (collapsed flag only; no raise).

    * M3: A/B/C/D gate interventions (dynamic gate / g=0.5 / zero expert / shift).
    * P1: A/B/C/D 1D-PFGA interventions (dynamic alpha / uniform 1/3 / zero
      residual / cyclic half-length alpha shift) + per-layer P1 telemetry
      (alpha_mean/alpha_std/tanh_beta_mean/pfga_residual_norm on valid frames);
      P1 never triggers MoE collapse (collapsed=false, collapse_flags=[]).
    """
    report = dict(base_report)
    final_ev = V2.evaluate_v2(model, val_items, tok, device, intervention=None,
                              collect_stats=True, max_new_tokens=MAX_NEW_TOKENS,
                              generate_batch=8)
    routed = variant in ("M1", "M2", "M3", "M4")
    is_p1 = variant == "P1"
    final_flags = detect_router_collapse(variant, final_ev.get("router_stats")) \
        if routed else []
    interventions = {}
    if variant in ("M3", "P1"):
        interventions["A"] = final_ev
        for mode in ("B", "C", "D"):
            if (max_session_seconds is not None and t0 is not None
                    and (time.time() - t0) >= float(max_session_seconds)):
                steps = report.get("steps", {})
                raise SessionSoftStop(time.time() - t0,
                                      int(steps.get("successful_steps", 0)),
                                      int(steps.get("total_steps", 0)))
            interventions[mode] = V2.evaluate_v2(
                model, val_items, tok, device, intervention=mode, collect_stats=True,
                max_new_tokens=MAX_NEW_TOKENS, generate_batch=8)
    report["val"] = final_ev
    if variant in WB_VARIANTS:
        report["val"].update(cohort_diagnostics(model, val_items, tok, device, final_ev,
                                                 generate_batch=8))
    report["interventions"] = interventions
    if is_p1:
        from src.models import exp003_pfga as PFGA
        tel = PFGA.telemetry_pass(model, val_items, device, max_batch=8)
        report["router_telemetry"] = tel
        report["pfga_telemetry"] = tel
        report["per_layer_valid_frames"] = {k: v.get("n_valid_frames")
                                            for k, v in tel.items()}
        report["collapse_flags"] = []
        report["collapsed"] = False
    else:
        report["router_telemetry"] = final_ev.get("router_stats")
        report["per_layer_valid_frames"] = final_ev.get("per_layer_valid_frames")
        report["collapse_flags"] = list(final_flags)
        report["collapsed"] = bool(final_flags)
    report["nonfinite_count"] = V2.count_nonfinite(
        {"val": final_ev, "interventions": interventions,
         "steps": report.get("steps", {})})
    report_path = Path(unit_dir) / "d1_report.json"
    _atomic_json(report_path, report)
    return report, report_path


# ---------------------------------------------------------------------------
# deterministic per-(seed, epoch) training shuffle (fixes speaker-clustered order)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _epoch_order_cached(ids_tuple, seed: int, epoch: int):
    ids = list(ids_tuple)
    random.Random(int(seed) * 1000003 + int(epoch) * 7919 + 17).shuffle(ids)
    return tuple(ids)


def epoch_order(train_ids, seed: int = SEED, epoch: int = 0) -> list:
    """Deterministic, independent shuffle for each (seed, epoch).

    Depends only on (sorted train_ids, seed, epoch) — never on global RNG state,
    so a resumed run reproduces the exact current-epoch order.
    """
    return list(_epoch_order_cached(tuple(train_ids), int(seed), int(epoch)))


def train_batch_ids(train_ids, seed: int, step_idx: int, steps_per_epoch: int,
                    effective_batch: int = EFFECTIVE_BATCH) -> list:
    """Effective-batch utterance ids for 1-based successful step index.

    epoch = (step_idx-1)//steps_per_epoch ; epoch order is freshly shuffled by
    (seed, epoch); offset within the epoch indexes the epoch order.
    """
    n = len(train_ids)
    spe = max(1, int(steps_per_epoch))
    epoch = (int(step_idx) - 1) // spe
    offset = (int(step_idx) - 1) % spe
    order = epoch_order(train_ids, seed, epoch)
    start = offset * int(effective_batch)
    # last batch keeps the real remainder (e.g. 15 of 16) — no wrap-around duplicate
    return list(order[start:start + int(effective_batch)])


# ---------------------------------------------------------------------------
# formal unit executor (real audio path; only used under --mode d1)
# ---------------------------------------------------------------------------
def execute_unit(fold: str, variant: str, *, out_dir, cfg: dict, cfg_sha: str,
                 ledgers: D1Ledgers, manifest: dict, fold_roles: dict, reserved: set,
                 bundle_path: str, bundle_sha: str, model_dir: str, audio_roots,
                 device: str = "cuda", precision: str | None = None,
                 max_session_seconds: float | None = None,
                 resume: bool = False) -> dict:
    from functools import lru_cache

    import soundfile as sf
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    from src.train.run_loso_exp001 import build_labels
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    t0 = time.time()
    if sha256_file(CONFIG_PATH) != cfg_sha:
        raise EntryError("config sha drift during unit execution")
    base_file = Path(model_dir) / "model.safetensors"
    if base_file.exists() and sha256_file(base_file) != BASE_MODEL_SHA:
        raise EntryError("base model.safetensors sha mismatch")
    code_sha = code_digest()
    unit_id = f"{fold}|{variant}"
    udir = Path(out_dir) / "units" / _safe_unit(unit_id)
    udir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = udir / "ckpt"

    bundle = PKG.verify_bundle_file(bundle_path, bundle_sha, fold_roles, manifest,
                                    reserved, expected=WHITELIST_EXPECTED[fold])
    rows = bundle["rows"]
    train_ids = sorted(r["utt_id"] for r in rows if r["role"] == "train")
    val_ids = sorted(r["utt_id"] for r in rows if r["role"] == "val")
    if len(train_ids) != WHITELIST_EXPECTED[fold]["train"] or \
            len(val_ids) != WHITELIST_EXPECTED[fold]["val"]:
        raise EntryError("whitelist counts drift")

    proc = WhisperProcessor.from_pretrained(str(model_dir), local_files_only=True)
    tok = proc.tokenizer
    roots = [str(r) for r in audio_roots]
    speakers = set()
    for r in roots:
        p = Path(r)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    audio_index = build_audio_index(roots, anon)

    def _audio_path(u):
        rec = manifest[u]
        return audio_index[(rec["spk_anon"], rec["block"], rec["prompt_id"])]

    @lru_cache(maxsize=256)
    def base_feats(u):
        x, sr = sf.read(str(_audio_path(u)), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    @lru_cache(maxsize=4096)
    def base_samples(u):
        return int(sf.info(str(_audio_path(u))).frames)

    checks = {"prechecked": 0, "rejected": 0}
    view = AuditedAudioView(bundle, manifest, fold_roles, fold, reserved,
                            base_feats, base_samples, checks=checks)
    rows_by_id = {r["utt_id"]: r for r in rows}
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")

    def labels_fn(u):
        return list(build_labels(tok, manifest[u].get("word") or "", eot))

    val_items = []
    for uid in val_ids:
        row = rows_by_id[uid]
        val_items.append({
            "utt_id": uid, "speaker": row["spk_anon"],
            "severity": row.get("severity_band", ""), "cohort": row.get("cohort", ""),
            "features": view.features(uid), "labels": labels_fn(uid),
            "sample_count": view.sample_count(uid),
            "ref_text": manifest[uid].get("word") or ""})

    _spe = int(math.ceil(len(train_ids) / float(EFFECTIVE_BATCH)))

    def batch_provider(step_idx):
        ids = train_batch_ids(train_ids, SEED, step_idx, _spe, EFFECTIVE_BATCH)
        batch = []
        for uid in ids:
            row = rows_by_id[uid]
            batch.append({
                "utt_id": uid, "speaker": row["spk_anon"],
                "features": view.features(uid), "labels": labels_fn(uid),
                "sample_count": view.sample_count(uid)})
        return batch

    init_rng(SEED)
    model = build_unit_model(model_dir, variant, seed=SEED, device=device)
    if variant == "P1":
        expected_n = PFGA_EXPECTED_TRAINABLE
    elif variant in PROBE_EXPECTED_TRAINABLE:
        expected_n = int(PROBE_EXPECTED_TRAINABLE[variant])
    elif variant in LOC_EXPECTED_TRAINABLE:
        expected_n = int(LOC_EXPECTED_TRAINABLE[variant])
    elif variant in WB_EXPECTED_TRAINABLE:
        expected_n = int(WB_EXPECTED_TRAINABLE[variant])
    else:
        expected_n = int(cfg["expected_trainable_params"][variant])
    got_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if got_n != expected_n:
        raise EntryError(f"{variant}: trainable params {got_n} != {expected_n}")
    if variant in PROBE_VARIANTS:
        from src.models import exp003_probes as PROBES
        opt = PROBES.make_optimizer(
            model, variant, lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]), pretrained_lr=1e-5,
            pretrained_wd=0.0, betas=(0.9, 0.999))
    elif variant in LOC_VARIANTS:
        opt = LOC.make_optimizer(
            model, variant, lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.999))
    elif variant in WB_VARIANTS:
        opt = WB.make_optimizer(model, variant, betas=(0.9, 0.999))
    else:
        opt = V2.make_optimizer(model, lr=float(cfg["learning_rate"]),
                                betas=(0.9, 0.999),
                                weight_decay=float(cfg["weight_decay"]))
    steps_per_epoch = int(math.ceil(len(train_ids) / float(EFFECTIVE_BATCH)))
    total_steps = steps_per_epoch * int(cfg["max_epochs"])
    sched = V2.make_scheduler(opt, total_steps, float(cfg["warmup_fraction"]))
    precision = str(precision or cfg["precision"])
    if precision not in ("bf16", "fp16"):
        raise EntryError(f"unsupported precision {precision!r}")
    scaler = V2.make_scaler(precision, device)  # bf16 -> None, fp16 -> GradScaler
    meta = {"variant": variant, "fold": fold, "seed": SEED, "precision": precision,
            "config_sha256": cfg_sha, "base_sha256": BASE_MODEL_SHA,
            "code_sha256": code_sha, "data_slice_sha256": bundle.get("_bundle_sha256"),
            "shuffle_policy": SHUFFLE_POLICY}
    eng_cfg = {"steps_per_epoch": steps_per_epoch,
               "early_stopping_patience": patience_for_variant(variant, cfg),
               "max_grad_norm": 1.0, "seed": SEED, "max_consecutive_overflows": 3,
               "fold": fold, "precision": precision, "config_sha256": cfg_sha,
               "base_sha256": BASE_MODEL_SHA, "code_sha256": code_sha,
               "data_slice_sha256": bundle.get("_bundle_sha256"),
               "shuffle_policy": SHUFFLE_POLICY}
    engine = EngineV2(model, opt, sched, eng_cfg, device=device, scaler=scaler, meta=meta)
    if resume and (ckpt_dir / "ckpt.pt").exists():
        loaded = engine.load(ckpt_dir)  # strict R4.2 restore (meta/keys/shape/dtype/finite)
        if not loaded:
            raise EntryError("resume requested but ckpt.pt could not be loaded")
    soft = {"stopped": False, "checked": False}

    def _soft_hook(step_idx, _eng):
        if max_session_seconds is not None and (time.time() - t0) >= float(max_session_seconds):
            soft["stopped"] = True
            raise Interrupted(f"soft session stop at step {step_idx}")
    engine.eval_hook = _soft_hook
    if max_session_seconds is not None and (time.time() - t0) >= float(max_session_seconds):
        raise SessionSoftStop(time.time() - t0, engine.state.successful_steps, total_steps)
    loss_fn = V2.make_train_loss_fn(model, tok, device, precision,
                                    routable_engine=engine, micro_batch=4, grad_accum=4)
    def eval_fn():
        # 0.5-epoch selection: PURE val CE only (no generate) per R2/GPT plan.
        # Soft-stop interruption ONLY happens in engine.eval_hook AFTER the
        # checkpoint is written (_soft_hook), never between eval and save.
        return V2.evaluate_val_ce(model, val_items, device, max_batch=8)

    eval_every = float(cfg["eval_every_epochs"])
    step_stride = max(1, int(round(steps_per_epoch * eval_every)))
    eval_steps = sorted(set(list(range(step_stride, total_steps + 1, step_stride))
                            + [total_steps]))
    engine.run(total_steps, batch_provider, loss_fn, eval_fn, eval_steps=eval_steps,
               ckpt_dir=ckpt_dir)
    if soft["stopped"]:
        raise SessionSoftStop(time.time() - t0, engine.state.successful_steps, total_steps)
    if max_session_seconds is not None and (time.time() - t0) >= float(max_session_seconds):
        raise SessionSoftStop(time.time() - t0, engine.state.successful_steps, total_steps)
    restore = engine.load_best(ckpt_dir)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) \
        if str(device).startswith("cuda") and torch.cuda.is_available() else None
    base_report = {
        "experiment": "EXP003", "version": "v2.0.1", "mode": "d1",
        "unit_id": unit_id, "fold": fold, "variant": variant, "seed": SEED,
        "precision": precision, "validation_precision": "fp32",
        "master_weights": "fp32", "max_new_tokens": MAX_NEW_TOKENS,
        "selection_metric": "val_ce_loss",
        "params": {"trainable_params": got_n},
        "config_sha256": cfg_sha, "base_sha256": BASE_MODEL_SHA,
        "data_slice_sha256": bundle.get("_bundle_sha256"), "code_sha256": code_sha,
        "steps": {"total_steps": total_steps, "steps_per_epoch": steps_per_epoch,
                  "attempted_steps": engine.state.attempted_steps,
                  "successful_steps": engine.state.successful_steps,
                  "overflow_skips": engine.state.overflow_skips,
                  "best_step": engine.state.best_step,
                  "best_val_loss": engine.state.best_val_loss},
        "restore": {"best_step": restore["best_step"],
                    "loaded_best_step": restore["loaded_best_step"],
                    "final_step": restore["final_step"],
                    "ckpt_sha256": restore["ckpt_sha256"],
                    "best_sha256": restore["best_sha256"],
                    "best_equals_loaded": restore["best_step"] == restore["loaded_best_step"]},
        "dynamic_bias_trajectory": engine.state.bias_trajectory,
        "eval_history": engine.state.eval_history,
        "whitelist_checks": checks,
        "peak_gpu_mem_mb": peak_mb,
        "elapsed_seconds": round(time.time() - t0, 2),
        "stop_after_unit": True,
    }
    # R6/R2 fix: complete full validation + M3 A/B/C/D + write report BEFORE any
    # collapse handling.  Collapse is recorded as collapsed=true + collapse_flags,
    # never an exception that discards the training result.
    report, report_path = finalize_and_write_report(
        model, variant, val_items, tok, device, udir, base_report,
        max_session_seconds=max_session_seconds, t0=t0)
    final_flags = report.get("collapse_flags", [])
    collapsed = bool(report.get("collapsed", False))
    if max_session_seconds is not None and (time.time() - t0) >= float(max_session_seconds):
        raise SessionSoftStop(time.time() - t0, engine.state.successful_steps, total_steps)
    rec = {"fold": fold, "variant": variant, "elapsed_s": round(time.time() - t0, 3),
           "report_path": str(report_path), "report_sha256": sha256_file(report_path),
           "ckpt_sha256": restore["ckpt_sha256"], "best_sha256": restore["best_sha256"],
           "config_sha256": cfg_sha, "base_sha256": BASE_MODEL_SHA,
           "data_slice_sha256": bundle.get("_bundle_sha256"), "code_sha256": code_sha,
           "best_step": restore["best_step"], "final_step": restore["final_step"],
           "collapsed": collapsed, "collapse_flags": final_flags}
    return rec


# ---------------------------------------------------------------------------
# orchestrator (12-unit plan, ledgers, budget hard cap, idempotent skip)
# ---------------------------------------------------------------------------
def run_d1_plan(out_dir, *, execute_unit_fn, unit_kwargs=None,
                budget_cap_seconds: float = BUDGET_CAP_SECONDS,
                clock=time.time, folds=PLAN_FOLDS, variants=PLAN_VARIANTS) -> dict:
    ledgers = D1Ledgers(out_dir, budget_cap_seconds=budget_cap_seconds)
    plan = [(f, v) for f in folds for v in variants]
    unit_kwargs = dict(unit_kwargs or {})
    results = []
    status = "COMPLETED"
    stopped_reason = None
    for fold, variant in plan:
        unit_id = f"{fold}|{variant}"
        if ledgers.is_done(unit_id):
            results.append({"unit_id": unit_id, "status": "skipped_done"})
            continue
        if ledgers.remaining() <= 0:
            status = "STOPPED"
            stopped_reason = "budget_exhausted"
            break
        t0 = clock()
        try:
            rec = execute_unit_fn(fold, variant, out_dir=out_dir, ledgers=ledgers,
                                  **unit_kwargs) or {}
        except SessionSoftStop as exc:
            elapsed = max(float(exc.elapsed), max(0.0, clock() - t0))
            try:
                ledgers.charge(elapsed)
            except BudgetExceededError as bexc:
                ledgers.record_failure(unit_id, {
                    "status": "soft_stopped_budget_exceeded",
                    "error": f"{exc} | {bexc}", "elapsed_s": round(elapsed, 3),
                    "saved_steps": exc.saved_steps})
            else:
                ledgers.record_failure(unit_id, {
                    "status": "soft_stopped", "error": str(exc),
                    "elapsed_s": round(elapsed, 3), "saved_steps": exc.saved_steps})
            status = "STOPPED"
            stopped_reason = "session_soft_stop"
            break
        except BudgetExceededError as exc:
            elapsed = max(0.0, clock() - t0)
            try:
                ledgers.charge(elapsed)
            except BudgetExceededError as bexc:
                ledgers.record_failure(unit_id, {
                    "status": "budget_exceeded", "error": f"{exc} | {bexc}",
                    "elapsed_s": round(elapsed, 3)})
            else:
                ledgers.record_failure(unit_id, {
                    "status": "budget_exceeded", "error": str(exc),
                    "elapsed_s": round(elapsed, 3)})
            status = "STOPPED"
            stopped_reason = "budget_exceeded"
            break
        except KeyboardInterrupt as exc:
            elapsed = max(0.0, clock() - t0)
            try:
                ledgers.charge(elapsed)
            except BudgetExceededError as bexc:
                ledgers.record_failure(unit_id, {
                    "status": "interrupted_budget_exceeded",
                    "error": f"{exc} | {bexc}", "elapsed_s": round(elapsed, 3)})
                status = "STOPPED"
                stopped_reason = "budget_exceeded"
                break
            ledgers.record_failure(unit_id, {
                "status": "interrupted", "error_type": type(exc).__name__,
                "error": str(exc) or "KeyboardInterrupt",
                "elapsed_s": round(elapsed, 3)})
            status = "STOPPED"
            stopped_reason = "interrupted"
            break
        except Exception as exc:
            elapsed = max(0.0, clock() - t0)
            try:
                ledgers.charge(elapsed)
            except BudgetExceededError as bexc:
                ledgers.record_failure(unit_id, {
                    "status": "failed_budget_exceeded", "error": str(exc),
                    "budget_error": str(bexc), "error_type": type(exc).__name__,
                    "elapsed_s": round(elapsed, 3)})
                status = "STOPPED"
                stopped_reason = "budget_exceeded"
                break
            ledgers.record_failure(unit_id, {
                "status": "failed", "error_type": type(exc).__name__,
                "error": str(exc), "elapsed_s": round(elapsed, 3)})
            results.append({"unit_id": unit_id, "status": "failed",
                            "error_type": type(exc).__name__})
            continue
        else:
            elapsed = max(float(rec.get("elapsed_s", 0.0)), max(0.0, clock() - t0))
            try:
                ledgers.charge(elapsed)
            except BudgetExceededError as bexc:
                ledgers.record_failure(unit_id, {
                    "status": "completed_but_budget_exceeded",
                    "error": str(bexc), "elapsed_s": round(elapsed, 3)})
                status = "STOPPED"
                stopped_reason = "budget_exceeded"
                break
            keep = {k: rec.get(k) for k in
                    ("fold", "variant", "elapsed_s", "report_path", "report_sha256",
                     "ckpt_sha256", "best_sha256", "config_sha256", "base_sha256",
                     "data_slice_sha256", "code_sha256", "best_step", "final_step",
                     "collapsed", "collapse_flags")}
            ledgers.record_completion(unit_id, keep)
            results.append({"unit_id": unit_id, "status": "completed",
                            "elapsed_s": round(elapsed, 3)})
    all_done = all(ledgers.is_done(f"{f}|{v}") for f, v in plan)
    if status != "STOPPED":
        status = "COMPLETED" if all_done else "INCOMPLETE"
    summary = {
        "experiment": "EXP003", "version": "v2.0.1", "mode": "d1_plan",
        "status": status, "stopped_reason": stopped_reason,
        "plan_units": len(plan),
        "completed_units": sum(1 for f, v in plan if ledgers.is_done(f"{f}|{v}")),
        "charged_seconds": round(float(ledgers.budget["charged_seconds"]), 3),
        "cap_seconds": float(ledgers.budget["cap_seconds"]),
        "budget_overrun": bool(ledgers.budget.get("overrun", False)),
        "collapsed_units": sorted(uid for uid, rec in ledgers.completed.items()
                                  if rec.get("collapsed")),
        "results": results,
        "recent_failures": ledgers.failures[-12:],
        "config_sha256": PINNED_CONFIG_SHA256,
        "execute_unit_elapsed_billed": True,
        "idempotent_skip": True,
        "mode_isolation": "smoke_only != d1_plan",
    }
    _atomic_json(Path(out_dir) / "d1_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["d1", "smoke"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--audio-root", action="append", default=[])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--fold-csv", default="")
    ap.add_argument("--reserved", action="append", default=[])
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--bundle-sha-json", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=["bf16", "fp16"], default=None)
    ap.add_argument("--max-session-seconds", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget-seconds", type=float, default=None)
    ap.add_argument("--folds", default="fold_05,fold_08")
    ap.add_argument("--variants", default="V0,V1,M1,M2,M3,M4")
    args = ap.parse_args(argv)
    plan = mode_plan(args.mode)
    if plan == ["smoke_only"]:
        # Smoke is strictly isolated: run the synthetic smoke driver and RETURN.
        import subprocess

        smoke = REPO / "scripts/exp003_v2_smoke.py"
        cmd = [sys.executable, "-u", str(smoke), "--driver", "--out-dir",
               str(Path(args.out_dir) / "smoke_only"),
               "--model-dir", args.model_dir, "--device", args.device,
               "--precision", "fp16", "--seed", "42"]
        return int(subprocess.call(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}))
    cfg, cfg_sha = load_pinned_config(args.config)
    budget = BUDGET_CAP_SECONDS if args.budget_seconds is None else float(args.budget_seconds)
    if budget > BUDGET_CAP_SECONDS:
        raise EntryError("budget exceeds the frozen 108,000 s (30 GPU-h) hard cap")
    manifest = PKG.load_manifest(args.manifest)
    fold_roles, _ = PKG.load_fold_roles(args.fold_csv)
    reserved = PKG.load_reserved(args.reserved)
    bundles = json.loads(Path(args.bundle_sha_json).read_text(encoding="utf-8"))
    folds = tuple(x.strip() for x in args.folds.split(",") if x.strip())
    variants = tuple(x.strip() for x in args.variants.split(",") if x.strip())
    for f in folds:
        if f not in PLAN_FOLDS:
            raise EntryError(f"fold {f} not in frozen plan")
    for v in variants:
        if v not in SUPPORTED_VARIANTS:
            raise EntryError(f"variant {v} not in supported variants {SUPPORTED_VARIANTS}")

    def _exec(fold, variant, **kw):
        info = bundles["folds"][fold]
        return execute_unit(
            fold, variant, cfg=cfg, cfg_sha=cfg_sha, manifest=manifest,
            fold_roles=fold_roles, reserved=reserved,
            bundle_path=info["file"], bundle_sha=info["sha256"],
            model_dir=args.model_dir, audio_roots=args.audio_root,
            device=args.device, precision=args.precision,
            max_session_seconds=args.max_session_seconds, resume=args.resume, **kw)

    summary = run_d1_plan(args.out_dir, execute_unit_fn=_exec,
                          budget_cap_seconds=budget, folds=folds, variants=variants)
    return exit_code_for_summary(summary)


if __name__ == "__main__":
    raise SystemExit(main())
