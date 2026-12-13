"""CPU-only dry-run self-test for the Gate C trainer.

Verifies, without torch and without a GPU:

* frozen config parsing (and the rejections it must enforce),
* effective-batch and step arithmetic,
* the cosine-with-warmup learning-rate curve,
* resume/ledger semantics,
* idempotent prediction merging on disk.

Writes ``dryrun_unit_tests.json`` next to the other Gate C artefacts.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .run_loso_exp001 import (Config, append_predictions_atomic, is_done, load_state,
                              lr_scale, merge_predictions, parse_config, plan_steps,
                              save_state_atomic, state_key, steps_per_epoch)


class Suite:
    def __init__(self, name):
        self.name = name
        self.tests = []

    def check(self, category, name, expected, actual, note=None, tol=1e-9):
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            ok = abs(float(expected) - float(actual)) <= tol
        else:
            ok = expected == actual
        self.tests.append({"category": category, "name": name, "expected": expected,
                           "actual": actual, "passed": bool(ok), "note": note})

    def raises(self, category, name, exc, fn, note=None):
        try:
            fn()
            self.tests.append({"category": category, "name": name,
                               "expected": exc.__name__, "actual": "no exception",
                               "passed": False, "note": note})
        except exc as e:
            self.tests.append({"category": category, "name": name,
                               "expected": exc.__name__, "actual": str(e)[:120],
                               "passed": True, "note": note})
        except Exception as e:  # noqa: BLE001
            self.tests.append({"category": category, "name": name,
                               "expected": exc.__name__,
                               "actual": f"{type(e).__name__}: {e}",
                               "passed": False, "note": note})

    @property
    def n_passed(self):
        return sum(1 for t in self.tests if t["passed"])

    def as_dict(self):
        return {"suite": self.name, "n_tests": len(self.tests),
                "n_passed": self.n_passed,
                "all_passed": self.n_passed == len(self.tests),
                "tests": self.tests}


def run(vocab_path=None, canonical_path=None) -> dict:
    s = Suite("gate_c_dryrun")

    # ---- config parsing -------------------------------------------------
    cfg = parse_config()
    s.check("config", "default effective batch", 16, cfg.effective_batch)
    s.check("config", "LoRA lr", 1e-4, cfg.raw["lr_lora"])
    s.check("config", "full-FT lr", 1e-5, cfg.raw["lr_full_ft"])
    s.check("config", "weight decay", 0.01, cfg.raw["weight_decay"])
    s.check("config", "betas", [0.9, 0.999], cfg.raw["betas"])
    s.check("config", "warmup fraction", 0.10, cfg.raw["warmup_fraction"])
    s.check("config", "max epochs", 10, cfg.raw["max_epochs"])
    s.check("config", "patience is evaluations", 4, cfg.raw["early_stopping_patience"])
    s.check("config", "precision", "bf16", cfg.raw["precision"])
    s.check("config", "protocol", "loso_15fold_v1_1", cfg.raw["protocol_id"])
    s.raises("config", "unknown key rejected", ValueError,
             lambda: parse_config({"not_a_key": 1}))
    s.raises("config", "non-cosine scheduler rejected", ValueError,
             lambda: parse_config({"scheduler": "linear"}))
    s.raises("config", "non-AdamW optimizer rejected", ValueError,
             lambda: parse_config({"optimizer": "SGD"}))
    s.raises("config", "non-M5 evaluation channel rejected", ValueError,
             lambda: parse_config({"mic": 4}))
    s.raises("config", "RMS normalisation rejected", ValueError,
             lambda: parse_config({"rms_normalization": True}))
    s.raises("config", "augmentation rejected", ValueError,
             lambda: parse_config({"augmentation": True}))
    s.raises("config", "wrong lexicon rejected", ValueError,
             lambda: parse_config({"lexicon_id": "uaspeech_canonical_155"}))

    # ---- arithmetic -----------------------------------------------------
    s.check("arithmetic", "steps_per_epoch(17571, 16)", 1099,
            steps_per_epoch(17571, 16))
    s.check("arithmetic", "steps_per_epoch floors up", 2, steps_per_epoch(17, 16))
    plan = plan_steps(17571, cfg)
    s.check("arithmetic", "total steps", 10990, plan["total_steps"])
    s.check("arithmetic", "warmup steps", 1099, plan["warmup_steps"])
    s.check("arithmetic", "evaluations per epoch", 2, plan["evals_per_epoch"])
    s.check("arithmetic", "steps per eval", 549, plan["steps_per_eval"])
    s.check("arithmetic", "max evaluations", 20, plan["max_evaluations"])
    s.raises("arithmetic", "zero samples rejected", ValueError,
             lambda: steps_per_epoch(0, 16))

    # ---- LR schedule ----------------------------------------------------
    total, wf = plan["total_steps"], cfg.raw["warmup_fraction"]
    s.check("lr", "first step is one warmup increment", 1 / 1099, lr_scale(1, total, wf),
            tol=1e-9)
    s.check("lr", "peaks at end of warmup", 1.0, lr_scale(plan["warmup_steps"], total, wf))
    s.check("lr", "decays to zero at the end", 0.0, lr_scale(total, total, wf))
    mid = lr_scale(total // 2, total, wf)
    s.check("lr", "mid-run value is below peak", True, 0.0 < mid < 1.0,
            note=f"lr_scale(mid) = {mid:.4f}")
    post = [lr_scale(x, total, wf) for x in range(plan["warmup_steps"], total, 97)]
    s.check("lr", "monotonically decreasing after warmup", True,
            all(post[i] >= post[i + 1] - 1e-12 for i in range(len(post) - 1)))
    s.check("lr", "never negative", True, min(post) >= 0.0)

    # ---- ledger / resume ------------------------------------------------
    state = {"protocol_id": cfg.raw["protocol_id"], "seed": 42, "completed": {}}
    s.check("resume", "nothing done initially", False, is_done(state, state_key("fold_00", "B2", 42)))
    state["completed"][state_key("fold_00", "B2", 42)] = {"n_utterances": 750}
    s.check("resume", "completed unit is skipped", True,
            is_done(state, state_key("fold_00", "B2", 42)))
    s.check("resume", "different system not skipped", False,
            is_done(state, state_key("fold_00", "B3", 42)))
    s.check("resume", "different seed not skipped", False,
            is_done(state, state_key("fold_00", "B2", 43)))

    # ---- idempotent merge in memory -------------------------------------
    a = [{"system": "B2", "seed": 42, "fold_id": "fold_00", "utt_id": "u1"}]
    b = [{"system": "B2", "seed": 42, "fold_id": "fold_00", "utt_id": "u2"}]
    s.check("merge", "disjoint rows add", 2, len(merge_predictions(a, b)))
    s.check("merge", "re-adding the same row does not duplicate", 1,
            len(merge_predictions(a, a)))
    s.check("merge", "a re-run replaces rather than appends", 2,
            len(merge_predictions(a + b, b)))
    s.check("merge", "fold is part of the key", 2,
            len(merge_predictions(a, [{"system": "B2", "seed": 42,
                                       "fold_id": "fold_01", "utt_id": "u1"}])))

    # ---- on-disk atomic path -------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "preds.jsonl.gz"
        n1 = append_predictions_atomic(p, a + b)
        n2 = append_predictions_atomic(p, b)
        import gzip
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows = [json.loads(x) for x in fh if x.strip()]
        s.check("merge", "on-disk merge is idempotent", (2, 2), (n1, n2))
        s.check("merge", "on-disk row count matches", 2, len(rows))
        s.check("merge", "no .tmp file left behind", False,
                (Path(td) / "preds.jsonl.gz.tmp").exists())

        sp = Path(td) / "state.json"
        save_state_atomic(sp, state)
        rt = load_state(sp)
        s.check("resume", "state round-trips", True,
                is_done(rt, state_key("fold_00", "B2", 42)))
        s.check("resume", "state records updated_at", True, "updated_at" in rt)
        s.check("resume", "missing state file starts empty", {},
                load_state(Path(td) / "nope.json")["completed"])

    # ---- frozen artefacts ----------------------------------------------
    if vocab_path and Path(vocab_path).exists():
        from src.eval import dsr_metrics as M
        from src.eval.recompute import load_lexicon_words
        words = load_lexicon_words(vocab_path)
        s.check("lexicon", "trainer lexicon matches the frozen 449 fingerprint", True,
                M.verify_lexicon("uaspeech_full_449", words)["matches_frozen_fingerprint"])

    payload = {"schema_version": "1.0", "suite_name": s.name,
               "purpose": "CPU dry-run of the Gate C trainer wiring",
               "note": ("no torch, no model and no GPU were used; the GPU training "
                        "path is exercised by the first fold of Gate C"),
               **s.as_dict()}
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=None)
    args = ap.parse_args(argv)
    payload = run(args.vocab)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps({"out": args.out,
                      "tests": f"{payload['n_passed']}/{payload['n_tests']}",
                      "all_passed": payload["all_passed"],
                      "failed": [t["name"] for t in payload["tests"] if not t["passed"]]},
                     indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
