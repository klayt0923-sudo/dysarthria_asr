"""EXP003 v0.2 — D1 internal development-screening runner (train/val only).

Hard isolation
--------------
* only the two fixed dev folds (`fold_05`, `fold_08`) are touched;
* only their **train** and **val** speakers are ever loaded. The outer test split
  and Block-2 (`block2_ctest_pbdsr2024`) are unreachable: ``role_ids(..., "test")``
  raises :class:`TestAccessError`, the config must declare ``loso_15fold_v1_1``,
  and the runner never builds test ids at all (there is no test loader);
* ``assert_no_test_leak`` re-checks every id list against the fold's test speaker.

Reused from EXP001: ``engine.Engine`` (0.5-epoch snapshots, atomic replace,
forced ``best.pt`` restore, early stopping on the pure val CE loss),
``accum_micro_batches`` (non-empty gradient accumulation), the fp32 token-weighted
validation loss and the C0-4 control diagnostics.

Locked loss: ``L_total = L_ce + 0.01 * L_bal`` for V3/V4 (``lambda_bal = 0`` for
the others). Early stopping and ``best.pt`` selection use the **pure validation
CE loss** only.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CONFIG_PATH = REPO / "experiments/exp_003_innovation/exp003_config.yaml"
PINNED_CONFIG_SHA256 = "8793dc51c9502f417abb2441567a214a083f7b00a1633fddd8e4b4a83b2c972a"
PINNED_MAX_NEW_TOKENS = 64
PROTOCOL_ID = "loso_15fold_v1_1"
ALLOWED_ROLES = ("train", "val")
FORBIDDEN_ROLES = ("test",)
FORBIDDEN_PROTOCOLS = ("block2_ctest_pbdsr2024",)
D1_GPU_HOURS_CAP = 45.0
BALANCE_LAMBDA = 0.01


class TestAccessError(RuntimeError):
    """Anything that tries to reach the outer test split or Block-2."""


class BudgetExceeded(RuntimeError):
    """D1 GPU-hour cap (45 h) was exceeded."""


class ProtocolViolation(RuntimeError):
    """The run tried to use a protocol other than loso_15fold_v1_1."""


# ---------------------------------------------------------------------------
# Frozen config
# ---------------------------------------------------------------------------
def load_pinned_config(path=None):
    """Load the single frozen v0.2 config and verify its sha256."""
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
    print(f"[config] {p.name} sha256={digest[:16]}… variants={cfg['d1']['variants']}")
    return cfg, digest


# ---------------------------------------------------------------------------
# Data helpers (train/val only)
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

    Ties are broken deterministically by ``random.Random(seed)`` over the sorted
    candidate list. With seed=42 on loso_15fold.csv this selects fold_05 and
    fold_08 (profound+mild | severe+moderate -> all four bands).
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


def role_ids(manifest, fold_roles, fold_id, role):
    """M5 utterance ids of a fold's speakers with ``role``; test is forbidden."""
    if role in FORBIDDEN_ROLES:
        raise TestAccessError(
            f"D1 is a train/val-only development screen; role {role!r} is forbidden")
    if role not in ALLOWED_ROLES:
        raise ValueError(f"role must be one of {ALLOWED_ROLES}, got {role!r}")
    spks = {s for s, r in fold_roles[fold_id].items() if r == role}
    return [u for u, rec in manifest.items()
            if rec["spk_anon"] in spks and "5" in (rec.get("mics") or "").split()]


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
# Training (one variant, one fold)
# ---------------------------------------------------------------------------
def train_variant(variant, *, model_factory, train_ids, val_ids, manifest, feats_fn,
                  labels_fn, decode_fn, cfg, ckpt_dir, device="cpu",
                  interrupt_after_eval=None, budget_seconds=None, log=None):
    """Train one adaptation variant on one dev fold and restore its best snapshot.

    ``feats_fn(utt_id) -> (80, T)``, ``labels_fn(ids) -> LongTensor`` and
    ``decode_fn(ids) -> list[str]`` are injected so the loop is testable on CPU
    without audio or a tokenizer.
    """
    import torch
    from src.eval import dsr_metrics as M
    from src.models.exp003_adapters import inject_variant
    from .engine import Engine, Interrupted
    from .run_loso_exp001 import (_chunk_loss, accum_micro_batches,
                                  evaluate_validation, lr_scale)

    log = log or (lambda *a, **k: None)
    train_cfg = cfg["training"]
    t0 = time.time()
    model = model_factory()
    handles = inject_variant(model, variant)
    model = model.to(device)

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
                            labels=labels_fn(sub))
                loss = out.loss
            total_loss = loss
            if lambda_bal > 0.0 and module_b is not None:
                total_loss = loss + lambda_bal * module_b.balance_loss()
            (total_loss / len(micro)).backward()
            total += float(total_loss.detach().item()) / len(micro)
        torch.nn.utils.clip_grad_norm_(params, float(train_cfg["max_grad_norm"]))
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
    router_evals = []

    def evaluate(_split):
        _budget_check()
        res = evaluate_validation(model, val_ids, manifest, ctl_speakers,
                                  feats_fn, labels_fn, device, macro_wer_fn)
        if module_b is not None and getattr(module_b, "_probs", None) is not None:
            probs = module_b._probs.detach()
            mask = module_b._mask.detach()
            ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item())
            loads = mask.mean(dim=0)
            router_evals.append({"entropy": ent,
                                 "max_expert_load": float(loads.max().item())})
        return res

    engine = Engine(model, opt, sched,
                    {"seed": int(cfg["seed"]),
                     "per_device_batch_size": eff,
                     "steps_per_epoch": steps_per_epoch,
                     "steps_per_eval": steps_per_eval,
                     "max_epochs": max_epochs,
                     "early_stopping_patience": int(train_cfg["early_stopping_patience"])},
                    device=device)
    ckpt_dir = Path(ckpt_dir)
    if (ckpt_dir / "ckpt.pt").exists():
        engine.load(ckpt_dir)
    order = list(train_ids)
    random.Random(int(cfg["seed"])).shuffle(order)
    if interrupt_after_eval is not None:
        def _hook(i, _e):
            if i == interrupt_after_eval:
                raise Interrupted("simulated interruption")
        engine.eval_hook = _hook
    result = engine.run(order, train_step, evaluate, ckpt_dir=ckpt_dir)

    restore = result.get("restore")
    if not restore:
        raise RuntimeError(f"{variant}: best.pt was not restored")
    if int(restore["loaded_best_step"]) != int(result["best_step"]):
        raise AssertionError("loaded_best_step != best_step")

    # final metrics on the restored best weights, val only
    val_ce, n_tok = _chunk_loss(model, val_ids, feats_fn, labels_fn, device)
    by_spk = {}
    for u in val_ids:
        by_spk.setdefault(manifest[u]["spk_anon"], []).append(u)
    per_spk_wer = {spk: macro_wer_fn(ids) for spk, ids in by_spk.items()}
    patient = [s for s in by_spk if manifest[by_spk[s][0]].get("cohort") == "dysarthric"]
    control = [s for s in by_spk if manifest[by_spk[s][0]].get("cohort") == "control"]

    def _mean(values):
        return float(sum(values) / len(values)) if values else None

    max_load = max((r["max_expert_load"] for r in router_evals), default=None)
    entropy = _mean([r["entropy"] for r in router_evals]) if router_evals else None
    threshold = float(cfg["d1"]["abort"]["collapse_max_expert_load"])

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
        "router_entropy": entropy,
        "max_expert_load": max_load,
        "router_collapsed": bool(max_load is not None and max_load >= threshold),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Production data path (GPU-ready; never touches test or Block-2)
# ---------------------------------------------------------------------------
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP003 v0.2 D1 development screen")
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
                    help="override the D1 cap (must not exceed 45 GPU-h)")
    args = ap.parse_args(argv)

    cfg, cfg_sha = load_pinned_config(args.config)
    guard_protocol(cfg["protocol"])
    dev_folds, coverage = select_dev_folds(args.folds, seed=int(cfg["d1"]["seed"]))
    if dev_folds != list(cfg["d1"]["dev_folds"]):
        raise ProtocolViolation(
            f"config dev_folds {cfg['d1']['dev_folds']} != rule {dev_folds}")
    manifest = load_manifest(args.manifest)
    roles = load_fold_roles(args.folds)

    budget = args.budget_seconds
    if budget is not None and budget > D1_GPU_HOURS_CAP * 3600:
        raise BudgetExceeded("budget beyond the 45 GPU-h D1 cap")

    report = {"schema_version": "1.0", "experiment": "EXP003", "phase": "D1",
              "config_sha256": cfg_sha, "protocol": cfg["protocol"],
              "dev_folds": dev_folds, "severity_coverage": coverage,
              "variants": list(cfg["d1"]["variants"]), "runs": []}

    import torch
    from src.audits.common import build_speaker_map, load_salt
    from src.exp.gate_b_smoke import build_audio_index
    from transformers import WhisperProcessor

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
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    from .run_loso_exp001 import build_labels

    def labels_fn(ids):
        seqs = [build_labels(tok, manifest[u].get("word") or "", eot) for u in ids]
        mx = max(len(s) for s in seqs)
        lab = torch.full((len(seqs), mx), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            lab[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        return lab

    for fold_id in dev_folds:
        train_ids = role_ids(manifest, roles, fold_id, "train")
        val_ids = role_ids(manifest, roles, fold_id, "val")
        assert_no_test_leak(train_ids, manifest, roles, fold_id)
        assert_no_test_leak(val_ids, manifest, roles, fold_id)
        feats = _build_featuriser(audio_index, manifest, proc)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for variant in cfg["d1"]["variants"]:
            holder = {}

            def factory(_v=variant, _h=holder):
                from transformers import WhisperForConditionalGeneration
                m = WhisperForConditionalGeneration.from_pretrained(
                    args.model_dir, local_files_only=True, dtype=torch.float32)
                _h["model"] = m
                return m

            def decode(ids, _h=holder, _dev=device):
                m = _h["model"]
                out = []
                for i in range(0, len(ids), 8):
                    chunk = ids[i:i + 8]
                    with torch.no_grad():
                        seq = m.generate(
                            torch.stack([feats(u) for u in chunk]).to(_dev),
                            max_new_tokens=PINNED_MAX_NEW_TOKENS, num_beams=1,
                            do_sample=False)
                    out.extend(tok.batch_decode(seq, skip_special_tokens=True))
                return [o.strip() for o in out]

            remaining = None
            if budget is not None:
                remaining = max(0.0, float(budget) - report.get("elapsed_s", 0.0))
            try:
                meta = train_variant(
                    variant, model_factory=factory, train_ids=train_ids,
                    val_ids=val_ids, manifest=manifest, feats_fn=feats,
                    labels_fn=labels_fn, decode_fn=decode, cfg=cfg,
                    ckpt_dir=Path(args.out_dir) / f"{fold_id}_{variant}",
                    device=device, budget_seconds=remaining)
            except Exception as exc:  # noqa: BLE001 - abort conditions
                report["aborted"] = {"fold_id": fold_id, "variant": variant,
                                     "error": f"{type(exc).__name__}: {exc}"}
                break
            meta["fold_id"] = fold_id
            report["runs"].append(meta)
            report["elapsed_s"] = round(report.get("elapsed_s", 0.0)
                                        + float(meta.get("elapsed_s", 0.0)), 2)
            if meta.get("router_collapsed"):
                report["aborted"] = {"fold_id": fold_id, "variant": variant,
                                     "error": "router collapse"}
                break
        if report.get("aborted"):
            break

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps({"runs": len(report["runs"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
