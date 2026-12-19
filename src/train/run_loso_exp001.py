"""EXP001 Gate C — resumable 15-fold LOSO trainer (phase 1 = seed 42).

Design
------
* **Fold-level atomic resume.** After each `(fold, system, seed)` finishes its
  inference, predictions are merged into one external ``predictions_seed<N>.jsonl.gz``
  (idempotent on ``(system, utt_id)``), the ledger ``progress_state.json`` is
  rewritten atomically, and only then is the checkpoint dropped. A crash at any
  point re-runs at most one unit.
* **Dry-run first.** ``--dry-run`` exercises config parsing, the LR schedule,
  effective-batch arithmetic, resume skipping and idempotent merging with **no
  torch, no model, no GPU**. This is what Gate C pre-assembly is allowed to run.
* **Reuses the validated Gate B primitives** (trie, LoRA wiring, audio index) by
  importing them, so the GPU path contains no newly invented logic beyond the
  schedule and the ledger.

Nothing in this module may run on a GPU unless the caller sets a real device.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROTOCOL_ID = "loso_15fold_v1_1"

# ---- frozen config: one file, one hash, one decoding budget -------------------
# v1.4: the config is the single source of truth and its sha256 is pinned here.
# A change to the file (including max_new_tokens) refuses to start until the
# constant is updated together with a new spec version.
PINNED_CONFIG_PATH = REPO / "experiments/exp_001_baseline/gate_c/config_phase1.json"
PINNED_CONFIG_SHA256 = "cd2bb809d206f59e42a872cc9fc796b1369b8789d59c867c1939572d1d67ac01"
PINNED_MAX_NEW_TOKENS = 64


def load_pinned_config(path=None) -> tuple:
    """Load the only config the trainer accepts and verify its sha256.

    Returns ``(raw, sha256)``. Any other path, a digest mismatch, or a decoding
    budget other than ``PINNED_MAX_NEW_TOKENS`` aborts before a model is built.
    """
    import hashlib

    p = Path(path).resolve() if path else PINNED_CONFIG_PATH.resolve()
    if p != PINNED_CONFIG_PATH.resolve():
        raise SystemExit(
            f"only the frozen config {PINNED_CONFIG_PATH.name} is accepted "
            f"(got {p.name}); a different config needs a new spec version")
    data = PINNED_CONFIG_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINNED_CONFIG_SHA256:
        raise SystemExit(
            f"frozen config sha256 mismatch: {digest} != {PINNED_CONFIG_SHA256}; "
            f"a config change needs a new spec version and a new pinned hash")
    raw = json.loads(data.decode("utf-8"))
    # Keys starting with "_" are documentation (``_comment``), not configuration.
    dropped = sorted(k for k in raw if str(k).startswith("_"))
    for k in dropped:
        raw.pop(k)
    if int(raw.get("max_new_tokens", -1)) != PINNED_MAX_NEW_TOKENS:
        raise SystemExit(
            f"max_new_tokens={raw.get('max_new_tokens')!r} but v1.4 locks "
            f"{PINNED_MAX_NEW_TOKENS}")
    print(f"[config] {p.name} sha256={digest[:16]}… "
          f"max_new_tokens={raw['max_new_tokens']} seed={raw['seed']}")
    return raw, digest


def accum_micro_batches(batch, accum: int) -> list:
    """Split ``batch`` into strided micro-batches, dropping empty ones.

    ``batch[g::accum]`` is empty when ``g >= len(batch)``. The v1.3 code fell back
    to ``or batch``, which re-visited samples already seen at ``g = 0`` and divided
    the loss by the *nominal* ``accum`` instead of the number of micro-batches that
    actually ran. Here every sample appears exactly once and the loss is scaled by
    the real count (see ``train_step``).
    """
    if int(accum) < 1:
        raise ValueError("accum must be >= 1")
    groups = []
    for g in range(int(accum)):
        sub = list(batch[g::int(accum)])
        if sub:
            groups.append(sub)
    return groups

# One utterance of log-mel features is ~0.9 MB (80 x 3000 float32). 512 of them
# keep the cache near 0.5 GB instead of letting it reach ~17 GB per fold.
FEATURE_CACHE_ENTRIES = 512

# ---------------------------------------------------------------------------
# Frozen Gate C configuration (SPEC v1.3 §3)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "protocol_id": PROTOCOL_ID,
    "systems": ["B0", "B1", "B2", "B3"],
    "seed": 42,
    "optimizer": "AdamW",
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "lr_lora": 1e-4,            # B1, B2
    "lr_full_ft": 1e-5,         # B3
    "per_device_batch_size": 4,
    "grad_accum": 4,
    "precision": "bf16",
    "scheduler": "cosine",
    "warmup_fraction": 0.10,
    "max_grad_norm": 1.0,
    "max_epochs": 10,
    "eval_every_epochs": 0.5,
    "early_stopping_patience": 4,   # number of evaluations, not epochs
    "max_new_tokens": 64,
    "mic": 5,
    "rms_normalization": False,
    "augmentation": False,
    "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
             "target_modules": ["q_proj", "v_proj"]},
    "lexicon_id": "uaspeech_full_449",
    "eval_mic": 5,
}


@dataclass
class Config:
    raw: dict = field(default_factory=lambda: dict(DEFAULTS))

    # -- convenient typed accessors -------------------------------------
    def __getitem__(self, k):
        return self.raw[k]

    @property
    def effective_batch(self) -> int:
        return int(self.raw["per_device_batch_size"]) * int(self.raw["grad_accum"])

    @property
    def lr_for(self) -> dict:
        return {"B1": self.raw["lr_lora"], "B2": self.raw["lr_lora"],
                "B3": self.raw["lr_full_ft"]}

    def as_dict(self) -> dict:
        return dict(self.raw)


REQUIRED_KEYS = tuple(DEFAULTS.keys())


def parse_config(raw: dict | None = None) -> Config:
    """Validate and freeze a Gate C config.

    Unknown keys are rejected, missing keys fall back to the frozen defaults, and
    the arithmetic invariants the schedule depends on are asserted.
    """
    raw = dict(DEFAULTS) if raw is None else {**DEFAULTS, **dict(raw)}
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown config key(s): {unknown}")
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"missing config key(s): {missing}")

    if raw["scheduler"] != "cosine":
        raise ValueError("only cosine is authorized")
    if raw["optimizer"] != "AdamW":
        raise ValueError("only AdamW is authorized")
    if not 0.0 <= float(raw["warmup_fraction"]) < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if int(raw["grad_accum"]) < 1:
        raise ValueError("grad_accum must be >= 1")
    if int(raw["early_stopping_patience"]) < 1:
        raise ValueError("patience must be >= 1 evaluation")
    if raw["precision"] not in ("bf16", "fp16", "fp32"):
        raise ValueError("unsupported precision")
    if raw["mic"] != 5 or raw["eval_mic"] != 5:
        raise ValueError("Gate C is pinned to the M5 evaluation channel")
    if raw["rms_normalization"] or raw["augmentation"]:
        raise ValueError("RMS normalisation and augmentation are out of scope for EXP001")
    if raw["lexicon_id"] not in ("uaspeech_full_449",):
        raise ValueError("the LOSO protocol uses uaspeech_full_449")
    return Config(raw)


# ---------------------------------------------------------------------------
# Schedule / arithmetic (pure, unit-tested on CPU)
# ---------------------------------------------------------------------------
def steps_per_epoch(n_samples: int, effective_batch: int) -> int:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    return math.ceil(n_samples / effective_batch)


def build_labels(tok, word: str, eot_id: int) -> list:
    """Training transcript for one utterance: normalised tokens + EOT.

    Empirically ``tokenizer(word).input_ids`` returns
    ``[<|startoftranscript|>, <|notimestamps|>, *tokens, <|endoftext|>]`` for
    whisper-small.en. Feeding that straight in as ``labels`` duplicates the start
    token (the model prepends ``decoder_start_token_id`` itself when shifting) and
    trains on the *unnormalised* surface form, e.g. ``roly-poly`` instead of the
    ``roly poly`` the decoder output is normalised to before scoring.
    """
    from src.eval import dsr_metrics as M

    ids = tok(M.dsr_normalize(word), add_special_tokens=False).input_ids
    return list(ids) + [int(eot_id)]


def plan_steps(n_train: int, cfg: Config) -> dict:
    spe = steps_per_epoch(n_train, cfg.effective_batch)
    total = spe * int(cfg.raw["max_epochs"])
    warmup = int(round(total * float(cfg.raw["warmup_fraction"])))
    evals_per_epoch = int(round(1.0 / float(cfg.raw["eval_every_epochs"])))
    return {
        "n_train": n_train,
        "effective_batch": cfg.effective_batch,
        "steps_per_epoch": spe,
        "max_epochs": int(cfg.raw["max_epochs"]),
        "total_steps": total,
        "warmup_steps": warmup,
        "evals_per_epoch": evals_per_epoch,
        "steps_per_eval": max(1, spe // max(1, evals_per_epoch)),
        "max_evaluations": evals_per_epoch * int(cfg.raw["max_epochs"]),
    }


def lr_scale(step: int, total_steps: int, warmup_fraction: float) -> float:
    """Learning-rate multiplier: linear warmup then cosine decay to zero.

    ``step`` is 1-based. At ``step == 1`` the multiplier is one warmup increment,
    at ``step == warmup_steps`` it is 1.0, and at ``step == total_steps`` it is 0.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    step = max(1, min(int(step), int(total_steps)))
    warmup = int(round(total_steps * warmup_fraction))
    if warmup > 0 and step <= warmup:
        return step / warmup
    if warmup >= total_steps:
        return 1.0
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# ---------------------------------------------------------------------------
# Checkpoint location (single source of truth)
# ---------------------------------------------------------------------------
def resolve_ckpt_dir(ckpt_root, fold_id: str, system: str):
    """``<ckpt_root>/<fold>/<system>`` — the directory that owns one ``ckpt.pt``.

    A missing ``ckpt_root`` means "no snapshots at all" (``None``), never "write
    them next to the repository". This is the only place the layout is decided:
    the trainer restores from it and the CPU selftest proves a restore from it, so
    a change here cannot silently desynchronise the two.
    """
    if not ckpt_root:
        return None
    return Path(ckpt_root) / str(fold_id) / str(system)


def prune_ckpt_dir(ckpt_dir) -> bool:
    """Drop the snapshots of one finished ``(fold, system)``.

    SPEC v1.3 §6 already requires temporary checkpoints to be cleaned after
    evaluation, and the arithmetic says why: a ``ckpt.pt`` carries the full base
    model (plus AdamW moments for B3), so 45 retained units need ~150 GB while the
    work filesystem has ~80 GB. The *ledger* is what makes a completed unit
    resumable; only an unfinished unit still needs its snapshot.
    """
    if ckpt_dir is None:
        return False
    d = Path(ckpt_dir)
    if not d.is_dir():
        return False
    shutil.rmtree(d, ignore_errors=True)
    try:
        d.parent.rmdir()          # keep ckpt_state/ tidy once the last system is gone
    except OSError:
        pass
    return True


# ---------------------------------------------------------------------------
# Ledger / idempotent predictions
# ---------------------------------------------------------------------------
def state_key(fold_id: str, system: str, seed: int) -> str:
    return f"{fold_id}|{system}|{int(seed)}"


def is_done(state: dict, key: str) -> bool:
    return key in (state.get("completed") or {})


def merge_predictions(existing, new_rows) -> list:
    """Idempotent merge keyed on ``(system, seed, fold_id, utt_id)``.

    ``fold_id`` is part of the key even though a LOSO test utterance belongs to
    exactly one fold: relying on that coincidence would make the merge silently
    wrong the day a subset or a re-split changes it.
    """
    def key(r):
        return (r["system"], int(r["seed"]), r.get("fold_id", ""), r["utt_id"])

    merged = {key(r): r for r in existing}
    for r in new_rows:
        merged[key(r)] = r
    return [merged[k] for k in sorted(merged)]


def append_predictions_atomic(path, new_rows) -> int:
    """Merge into an existing gz file and replace it atomically. Returns row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    existing.append(json.loads(line))
    merged = merge_predictions(existing, new_rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)          # atomic on the same filesystem
    return len(merged)


def save_state_atomic(path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {**state, "updated_at": datetime.now(timezone.utc).astimezone()
             .isoformat(timespec="seconds")}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_state(path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"protocol_id": PROTOCOL_ID, "completed": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def progress_table(state: dict) -> str:
    """Human-readable completion matrix (fold x system)."""
    systems = DEFAULTS["systems"]
    folds = sorted({k.split("|")[0] for k in (state.get("completed") or {})})
    if not folds:
        return "(no folds completed yet)"
    lines = ["fold     " + "  ".join(f"{s:>3s}" for s in systems) + "   utts"]
    for f in folds:
        marks = []
        utts = 0
        for s in systems:
            key = state_key(f, s, state.get("seed", 42))
            done = key in state["completed"]
            marks.append("  ok" if done else "   -")
            if done:
                utts += int(state["completed"][key].get("n_utterances", 0))
        lines.append(f"{f}  " + " ".join(marks) + f"  {utts:6d}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry run (CPU only: no torch, no model, no GPU)
# ---------------------------------------------------------------------------
def dry_run(cfg: Config, folds_csv: str, out_path: str, n_train_hint: int = 17571) -> dict:
    import tempfile

    plan = plan_steps(n_train_hint, cfg)
    sample = [lr_scale(s, plan["total_steps"], cfg.raw["warmup_fraction"])
              for s in (1, 2, plan["warmup_steps"], plan["total_steps"] // 2,
                        plan["total_steps"])]

    # exercise the ledger + idempotent merge against a throw-away predictions file
    tmpdir = Path(tempfile.mkdtemp(prefix="gatec_dry_"))
    pred_file = tmpdir / "predictions_dry.jsonl.gz"
    state = {"protocol_id": PROTOCOL_ID, "seed": int(cfg.raw["seed"]), "completed": {}}
    written = 0
    for fold in ("fold_00", "fold_01"):
        rows = [{"system": "B0", "seed": int(cfg.raw["seed"]),
                 "utt_id": f"SPK_{i:03d}_B1_CW1", "fold_id": fold,
                 "ref_text": "x", "ref_norm": "x", "hyp_norm": "x"}
                for i in range(1, 4)]
        written = append_predictions_atomic(pred_file, rows)
        state["completed"][state_key(fold, "B0", cfg.raw["seed"])] = {
            "n_utterances": len(rows), "fold_id": fold}
    # re-running fold_00 must not duplicate
    again = append_predictions_atomic(pred_file, [
        {"system": "B0", "seed": int(cfg.raw["seed"]),
         "utt_id": f"SPK_{i:03d}_B1_CW1", "fold_id": "fold_00",
         "ref_text": "x", "ref_norm": "x", "hyp_norm": "x"} for i in range(1, 4)])
    state_file = tmpdir / "state_dry.json"
    save_state_atomic(state_file, state)
    reloaded = load_state(state_file)
    skip_ok = (is_done(reloaded, state_key("fold_00", "B0", cfg.raw["seed"]))
               and not is_done(reloaded, state_key("fold_02", "B0", cfg.raw["seed"])))

    return {
        "plan": plan,
        "lr_curve_samples": sample,
        "idempotent_merge": {"rows_after_two_folds": written,
                             "rows_after_rerun": again,
                             "no_duplicates": written == again == 6},
        "resume_skip": {
            "fold_00_skipped": skip_ok,
            "state_reload_ok": reloaded.get("protocol_id") == PROTOCOL_ID,
        },
        "progress_table": progress_table(state),
        "config": cfg.as_dict(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP001 Gate C resumable LOSO trainer")
    ap.add_argument("--config", default=None, help="JSON file overriding frozen defaults")
    ap.add_argument("--folds", default=str(REPO / "experiments/exp_001_baseline/loso_15fold.csv"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--state", default=None, help="progress_state.json (external)")
    ap.add_argument("--preds", default=None, help="predictions_seed<N>.jsonl.gz (external)")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only wiring check; no model")
    ap.add_argument("--dry-run-out", default=None)
    ap.add_argument("--model-dir", default=os.environ.get("DSR_MODEL_DIR", ""))
    ap.add_argument("--manifest", default=str(REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"))
    ap.add_argument("--vocab", default=str(REPO / "experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz"))
    ap.add_argument("--audio-root", action="append", default=None)
    ap.add_argument("--ckpt-root", default=None,
                    help="external directory for 0.5-epoch full-state snapshots")
    ap.add_argument("--keep-ckpt", action="store_true",
                    help="keep finished units' snapshots (debug only; SPEC v1.3 §6 "
                         "cleans temporary checkpoints after evaluation)")
    args = ap.parse_args(argv)

    raw, config_sha256 = load_pinned_config(args.config)
    if args.seed is not None and int(args.seed) != int(raw["seed"]):
        raise SystemExit(
            f"--seed {args.seed} differs from the frozen seed {raw['seed']}; a new "
            f"seed needs its own frozen config and spec version")
    if args.seed is not None:
        raw["seed"] = args.seed
    cfg = parse_config(raw)
    cfg.raw["config_sha256"] = config_sha256
    cfg.raw["max_new_tokens"] = int(cfg.raw["max_new_tokens"])
    if cfg.raw["max_new_tokens"] != PINNED_MAX_NEW_TOKENS:
        raise SystemExit(f"max_new_tokens drift: {cfg.raw['max_new_tokens']}")
    cfg.raw["model_dir"] = args.model_dir or os.environ.get("DSR_MODEL_DIR", "")
    cfg.raw["ckpt_root"] = args.ckpt_root

    if not args.dry_run:
        from src.eval.recompute import load_lexicon_words
        cfg.raw["_words"] = load_lexicon_words(args.vocab)
        if not args.audio_root:
            raise SystemExit("--audio-root is required for the GPU path")
        if not args.state or not args.preds:
            raise SystemExit("--state and --preds are required for the GPU path")

    if args.dry_run:
        out = args.dry_run_out or str(REPO / "experiments/exp_001_baseline/gate_c/dryrun_report.json")
        res = dry_run(cfg, args.folds, out)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"dry_run": out, "plan": res["plan"],
                          "no_duplicates": res["idempotent_merge"]["no_duplicates"],
                          "resume_skip": res["resume_skip"]}, indent=2))
        return 0

    # ---- GPU path ------------------------------------------------------
    if not torch_available():
        raise SystemExit("no CUDA visible; refusing to start the GPU trainer")
    return run_gpu(cfg, args)


# ---------------------------------------------------------------------------
# GPU path (armed for Gate C; not executed in the CPU pre-assembly round)
# ---------------------------------------------------------------------------
def run_gpu(cfg: Config, args) -> int:
    import torch  # noqa: F401
    from src.exp.gate_b_smoke import (build_audio_index, load_fold, load_manifest,
                                      make_model, pick)
    from src.audits.common import build_speaker_map, load_salt

    state_path = Path(args.state)
    preds_path = Path(args.preds)
    state = load_state(state_path)
    state.setdefault("protocol_id", PROTOCOL_ID)
    state["seed"] = int(cfg.raw["seed"])
    state.setdefault("completed", {})

    fold_list = sorted({line.split(",")[0] for line in
                        open(args.folds, encoding="utf-8").read().splitlines()[1:]})

    manifest = load_manifest(args.manifest)
    roots = args.audio_root
    speakers = set()
    for root in roots:
        p = Path(root)
        if p.is_dir():
            speakers |= {d.name.upper() for d in p.iterdir() if d.is_dir()}
    anon = build_speaker_map(speakers, load_salt())
    index = build_audio_index(roots, anon)

    proc, tok = None, None

    from transformers import WhisperProcessor
    proc = WhisperProcessor.from_pretrained(cfg.raw["model_dir"], local_files_only=True)
    tok = proc.tokenizer

    for fold_id in fold_list:
        fold = load_fold(args.folds, fold_id)
        roles = fold["role"]
        train_spk = {s for s, r in roles.items() if r == "train"}
        val_spk = {s for s, r in roles.items() if r == "val"}
        test_spk = {s for s, r in roles.items() if r == "test"}
        cohort = {}
        for r in manifest.values():
            cohort.setdefault(r["spk_anon"], r["cohort"])
        train_ctrl = {s for s in train_spk if cohort.get(s) == "control"}

        rng = random.Random(int(cfg.raw["seed"]) + int(fold_id.split("_")[1]))
        train_all = pick(manifest, index, train_spk, rng, 10 ** 9, "train")
        train_ctl = pick(manifest, index, train_ctrl, rng, 10 ** 9, "train_ctl")
        val_ids = pick(manifest, index, val_spk, rng, 10 ** 9, "val")
        test_ids = pick(manifest, index, test_spk, rng, 10 ** 9, "test")

        for system in cfg.raw["systems"]:
            key = state_key(fold_id, system, cfg.raw["seed"])
            if is_done(state, key):
                print(f"[resume] skip {key}")
                continue
            t0 = time.time()
            rows, meta = train_and_evaluate(system, fold_id, train_all, train_ctl,
                                            val_ids, test_ids, manifest, proc, tok,
                                            index, cfg)
            n = append_predictions_atomic(preds_path, rows)
            state["completed"][key] = {
                "fold_id": fold_id, "system": system,
                "n_utterances": len(rows), "elapsed_s": round(time.time() - t0, 1),
                "epochs_run": meta["epochs_run"], "best_eval": meta["best_eval"],
                "selected_by": meta["selected_by"],
                # persisted so the Stage C1 gate can judge C0-4 from the ledger
                # alone, without re-running the model
                "b2_ctrl_val_diag": meta.get("b2_ctrl_val_diag"),
                "ckpt_used": meta.get("ckpt_used", False),
                # v1.4 inference provenance: which snapshot was actually decoded
                "best_step": meta.get("best_step"),
                "final_step": meta.get("final_step"),
                "loaded_best_step": meta.get("loaded_best_step"),
                "ckpt_sha256": meta.get("ckpt_sha256"),
                "best_sha256": meta.get("best_sha256"),
                "inference_model": meta.get("inference_model"),
            }
            save_state_atomic(state_path, state)
            # v1.4: snapshots are removed only AFTER the test inference has
            # completed (train_and_evaluate runs inference before returning rows).
            if not args.keep_ckpt and meta.get("inference_done"):
                dropped = prune_ckpt_dir(
                    resolve_ckpt_dir(cfg.raw.get("ckpt_root"), fold_id, system))
                if dropped:
                    print(f"[ckpt] pruned finished unit {fold_id}/{system} "
                          f"(ledger keeps it resumable)")
            print(progress_table(state))
    return 0


# ---------------------------------------------------------------------------
# Validation: one forward per utterance
# ---------------------------------------------------------------------------
def _chunk_loss(model, ids, feats, labels_fn, device, chunk=8):
    """Token-weighted validation loss over ``ids`` -> ``(mean_loss, n_tokens)``.

    This is the body the inline ``val_loss`` had, moved verbatim: same chunk size,
    same padding, same token weighting. A caller that passes the same ids gets the
    same numbers.
    """
    import torch

    model.eval()
    tot, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            lab = labels_fn(part)
            out = model(input_features=torch.stack([feats(u) for u in part]).to(device),
                        labels=lab)
            n = int((lab != -100).sum())
            tot += float(out.loss.item()) * n
            ntok += n
    return tot / max(ntok, 1), ntok


def evaluate_validation(model, val_ids, manifest, control_speakers, feats, labels_fn,
                        device, macro_wer_fn):
    """Mixed validation loss plus the C0-4 per-control-speaker entries.

    Deduped: every validation utterance is forwarded **once**. The previous
    implementation ran the mixed pass over all 3,060 validation utterances and then
    forwarded each control speaker again (2 x 765), so a third of the validation
    compute was a repeat of work already done.

    The per-speaker entries keep calling exactly what they called before - same
    ids, same order, same chunking - so their losses and WERs are unchanged; the
    mixed loss is the same token-weighted mean, accumulated per speaker instead of
    in one cross-speaker pass (``scripts/ab_validation.py`` measures the float
    reassociation on real weights).
    """
    from .engine import control_diagnostics

    by_spk = {}
    for u in val_ids:
        by_spk.setdefault(manifest[u]["spk_anon"], []).append(u)

    per, tot, ntok_all = {}, 0.0, 0
    for spk in sorted(by_spk):
        ids_spk = by_spk[spk]
        loss, ntok = _chunk_loss(model, ids_spk, feats, labels_fn, device)
        tot += loss * ntok
        ntok_all += ntok
        if spk in control_speakers:
            per[spk] = (macro_wer_fn(ids_spk), len(ids_spk), loss, ntok)

    return {"loss": tot / max(ntok_all, 1), "per_speaker": per,
            "control_summary": control_diagnostics(per) if per else None}


def train_and_evaluate(system, fold_id, train_all, train_ctl, val_ids, test_ids,
                       manifest, proc, tok, index, cfg) -> tuple:
    """One (fold, system): train with resume-free full schedule, then dual-decode test.

    Returns (prediction rows, meta). B0 skips training entirely.
    """
    import torch
    from src.exp.gate_b_smoke import (build_trie, make_allowed_fn, make_model)
    from src.eval import dsr_metrics as M
    import soundfile as sf

    device = "cuda"
    model, wrapper = make_model(cfg.raw["model_dir"], system)
    model = model.to(device)

    trie = build_trie(tok, cfg.raw["_words"])
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    allowed_fn = make_allowed_fn(trie, eot)

    @lru_cache(maxsize=FEATURE_CACHE_ENTRIES)
    def feats(u):
        """Log-mel features for one utterance.

        Bounded on purpose: one set of features is 80x3000 float32 = ~0.9 MB, and a
        fold trains on ~17.5k utterances, so an unbounded cache would climb past
        16 GB per (fold, system) and hand the OOM killer a fully trained model.
        The cap keeps ~0.5 GB resident; the spill cost is re-reading the WAV, which
        is negligible next to the forward pass it feeds.
        """
        p = index[(manifest[u]["spk_anon"], manifest[u]["block"],
                   manifest[u]["prompt_id"])]
        x, sr = sf.read(str(p), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return proc.feature_extractor(x, sampling_rate=sr,
                                      return_tensors="pt").input_features[0]

    def infer(ids, constrain):
        out = []
        model.eval()
        for i in range(0, len(ids), 8):
            chunk = ids[i:i + 8]
            kw = dict(max_new_tokens=int(cfg.raw["max_new_tokens"]), num_beams=1,
                      do_sample=False)
            if constrain:
                kw["prefix_allowed_tokens_fn"] = allowed_fn
            with torch.no_grad():
                seq = model.generate(torch.stack([feats(u) for u in chunk]).to(device), **kw)
            out.extend(tok.batch_decode(seq, skip_special_tokens=True))
        return [o.strip() for o in out]

    def macro_wer(ids):
        hyp = infer(ids, constrain=False)
        rows = []
        for u, h in zip(ids, hyp):
            rn = M.dsr_normalize(manifest[u]["word"] or "")
            e, n = M.wer_counts(rn, M.dsr_normalize(h))
            rows.append({"spk_anon": manifest[u]["spk_anon"], "edits_word": e,
                         "n_ref_words": n})
        return M.macro_mean(M.speaker_rates(M.aggregate_by_speaker(rows, "word")))

    meta = {"epochs_run": 0, "best_eval": None, "selected_by": "none"}
    train_ids = train_ctl if system == "B1" else train_all
    if system == "B1":
        # SPEC v1.3 §2: B1 validates and selects strictly on the two control
        # speakers. Restricting the validation set here -- rather than only
        # changing the number that gets reported -- means a patient utterance can
        # neither decide B1's stopping point nor be forwarded at all.
        val_ids = [u for u in val_ids if manifest[u]["cohort"] == "control"]
        if not val_ids:
            raise ValueError(f"{fold_id}: B1 has no control validation utterances")
    if system != "B0":
        from .engine import Engine

        plan = plan_steps(len(train_ids), cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr_for.get(system, cfg.raw["lr_full_ft"]),
                                betas=tuple(cfg.raw["betas"]),
                                weight_decay=float(cfg.raw["weight_decay"]))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_scale(s, plan["total_steps"], cfg.raw["warmup_fraction"]))
        autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        accum = int(cfg.raw["grad_accum"])
        bsz = int(cfg.raw["per_device_batch_size"])

        def _labels(ids):
            labs = [build_labels(tok, manifest[u]["word"] or "", eot) for u in ids]
            mx = max(len(s) for s in labs)
            lab = torch.full((len(labs), mx), -100, dtype=torch.long)
            for i, s in enumerate(labs):
                lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            return lab.to(device)

        ctl_spk = frozenset(manifest[u]["spk_anon"] for u in val_ids
                            if manifest[u]["cohort"] == "control")

        def evaluate(_split):
            return evaluate_validation(model, val_ids, manifest, ctl_spk, feats,
                                       _labels, device, macro_wer)

        def train_step(batch):
            model.train()
            opt.zero_grad(set_to_none=True)
            micro = accum_micro_batches(batch, accum)
            if not micro:
                raise ValueError("empty batch passed to train_step")
            total = 0.0
            for sub in micro:
                with autocast_ctx:
                    loss = model(input_features=torch.stack([feats(u) for u in sub]).to(device),
                                 labels=_labels(sub)).loss
                # v1.4: scale by the number of micro-batches that actually ran, not
                # by the nominal grad_accum (no ``or batch`` fallback, no repeats).
                (loss / len(micro)).backward()
                total += float(loss.item()) / len(micro)
            torch.nn.utils.clip_grad_norm_(params, float(cfg.raw["max_grad_norm"]))
            # step 1 and every 100th after it: the log must show the first bf16 step
            # landing with a finite loss before anyone waits hours on this run.
            step = int(engine.state.global_step) + 1
            if step == 1 or step % 100 == 0:
                lr = float(opt.param_groups[0]["lr"])
                gpu_gib = torch.cuda.memory_allocated() / 2 ** 30
                print(f"[train] {fold_id} {system} step {step}/{plan['total_steps']} "
                      f"loss {total:.4f} lr {lr:.3e} gpu {gpu_gib:.2f} GiB", flush=True)
            return total

        engine = Engine(model, opt, sched,
                        {"seed": int(cfg.raw["seed"]),
                         "per_device_batch_size": bsz * accum,
                         "steps_per_epoch": plan["steps_per_epoch"],
                         "steps_per_eval": plan["steps_per_eval"],
                         "max_epochs": int(cfg.raw["max_epochs"]),
                         "early_stopping_patience": int(cfg.raw["early_stopping_patience"])},
                        device=device)
        ckpt_dir = resolve_ckpt_dir(cfg.raw.get("ckpt_root"), fold_id, system)
        if ckpt_dir is not None:
            engine.load(ckpt_dir)
        order = list(train_ids)
        random.Random(int(cfg.raw["seed"])).shuffle(order)
        result = engine.run(order, train_step, evaluate, ckpt_dir=ckpt_dir)

        # v1.4: inference MUST run on the best snapshot, not on the last step.
        restore = result.get("restore")
        if ckpt_dir is None or not restore:
            raise RuntimeError(
                f"{fold_id}|{system}: no best.pt was restored; refusing to infer")
        if int(restore["loaded_best_step"]) != int(result["best_step"]):
            raise AssertionError(
                f"loaded_best_step {restore['loaded_best_step']} != best_step "
                f"{result['best_step']}")
        meta["best_step"] = result["best_step"]
        meta["final_step"] = restore["final_step"]
        meta["loaded_best_step"] = restore["loaded_best_step"]
        meta["ckpt_sha256"] = restore["ckpt_sha256"]
        meta["best_sha256"] = restore["best_sha256"]
        meta["inference_model"] = f"best.pt@step{restore['loaded_best_step']}"
        meta["epochs_run"] = round(result["epochs_run"], 3)
        meta["best_eval"] = (round(float(result["best_val_loss"]), 6)
                             if result["best_step"] >= 0 else None)
        meta["evaluations"] = result["evaluations"]
        meta["train_loss_first_last"] = (round(result["history"][0], 6),
                                        round(result["history"][-1], 6))
        ctrl = [h for h in engine.state.ctrl_history if h]
        meta["b2_ctrl_val_diag"] = ctrl[-1] if ctrl else None
        meta["selected_by"] = ("control-only validation (B1)" if system == "B1"
                              else "mixed validation loss (2 patients + 2 controls)")
        meta["ckpt_used"] = bool(ckpt_dir)

    rows = []
    hyp_open = infer(test_ids, constrain=False)
    hyp_closed = infer(test_ids, constrain=True)
    lex = {M.dsr_normalize(w) for w in cfg.raw["_words"]}
    for u, ho, hc in zip(test_ids, hyp_open, hyp_closed):
        rec = manifest[u]
        rn = M.dsr_normalize(rec["word"] or "")
        hn, hcn = M.dsr_normalize(ho), M.dsr_normalize(hc)
        ec, nc = M.cer_counts(rn, hn)
        ew, nw = M.wer_counts(rn, hn)
        if hcn and hcn not in lex:
            raise ValueError(f"closed decode escaped the lexicon: {hcn!r}")
        rows.append({
            "experiment_id": "EXP001", "protocol_id": PROTOCOL_ID, "system": system,
            "model_id": "openai/whisper-small.en", "decoder_id": "greedy_open_v1",
            "decoder_id_closed": "prefix_tree_closed_v1",
            "lexicon_id": cfg.raw["lexicon_id"], "normalizer": M.NORMALIZER_VERSION,
            "seed": int(cfg.raw["seed"]), "fold_id": fold_id, "utt_id": u,
            "spk_anon": rec["spk_anon"], "cohort": rec["cohort"],
            "severity_band": rec["severity_band"], "block": rec["block"],
            "prompt_id": rec["prompt_id"], "prompt_kind": rec["prompt_kind"],
            "word_length_chars": max(1, len(rn)), "mic": 5,
            "ref_text": (rec["word"] or "").strip(), "hyp_text": ho,
            "hyp_text_closed": hc, "ref_norm": rn, "hyp_norm": hn,
            "hyp_closed_norm": hcn, "n_ref_chars": nc, "n_ref_words": nw,
            "edits_char": ec, "edits_word": ew,
            "closed_exact_match": bool(hcn == rn),
        })
    meta["inference_done"] = True
    return rows, meta


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    raise SystemExit(main())
