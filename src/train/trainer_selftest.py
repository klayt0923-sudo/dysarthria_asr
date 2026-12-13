"""CPU regression test: interrupted-and-resumed training must equal continuous.

Runs a tiny linear model for two epochs with four validation points, then repeats
the run but hard-aborts right after the second validation point and resumes from
the snapshot. Asserts the resumed run reproduces the remaining losses, learning
rates and final parameters to within 1e-6, and checks the C0-4 control diagnostic
arithmetic against hand-computed values.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .engine import Engine, Interrupted, control_diagnostics

CFG = {"seed": 42, "per_device_batch_size": 4, "steps_per_epoch": 8,
       "steps_per_eval": 4, "max_epochs": 2, "early_stopping_patience": 99}


class Suite:
    def __init__(self):
        self.tests = []

    def check(self, name, ok, detail=""):
        self.tests.append({"name": name, "passed": bool(ok), "detail": str(detail)[:200]})


def make_world():
    g = torch.Generator().manual_seed(7)
    X = torch.randn(32, 6, generator=g)
    y = torch.randn(32, 1, generator=g)
    return X, y


def build():
    torch.manual_seed(42)
    model = torch.nn.Linear(6, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.999),
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    return model, opt, sched


def step_fn_factory(model, X, y):
    def step(batch):
        idx = torch.tensor(batch)
        out = model(X[idx])
        loss = torch.nn.functional.mse_loss(out, y[idx])
        loss.backward()
        return float(loss.item())
    return step


def eval_fn_factory(model, X, y):
    def evaluate(split):
        with torch.no_grad():
            pred = model(X)
            per_step = (pred - y).pow(2).mean(dim=1)
        # two synthetic control speakers, each with real identities
        a = per_step[:16]
        b = per_step[16:]
        return {
            "loss": float(per_step.mean().item()),
            "per_speaker": {
                "SPK_101": (float(a.mean().item()), 16, float(a.mean().item()), 16),
                "SPK_102": (float(b.mean().item()), 16, float(b.mean().item()), 16),
            },
        }
    return evaluate


def run_continuous(ckpt_dir, order):
    model, opt, sched = build()
    eng = Engine(model, opt, sched, CFG, device="cpu")
    out = eng.run(order, step_fn_factory(model, *make_world()),
                  eval_fn_factory(model, *make_world()), ckpt_dir=ckpt_dir)
    return out, {k: v.clone() for k, v in model.state_dict().items()}, eng


def run_interrupted(ckpt_dir, order):
    model, opt, sched = build()
    eng = Engine(model, opt, sched, CFG, device="cpu")

    def hook(eval_index, engine):
        if eval_index == 2:
            raise Interrupted("simulated booking window expiry")

    eng.eval_hook = hook
    try:
        eng.run(order, step_fn_factory(model, *make_world()),
                eval_fn_factory(model, *make_world()), ckpt_dir=ckpt_dir)
        raise AssertionError("interruption hook never fired")
    except Interrupted:
        pass

    model2, opt2, sched2 = build()
    eng2 = Engine(model2, opt2, sched2, CFG, device="cpu")
    loaded = eng2.load(ckpt_dir)
    resumed_from_step = eng2.state.global_step
    out = eng2.run(order, step_fn_factory(model2, *make_world()),
                   eval_fn_factory(model2, *make_world()), ckpt_dir=ckpt_dir)
    return out, {k: v.clone() for k, v in model2.state_dict().items()}, eng2, loaded, resumed_from_step


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Suite()
    order = list(range(32))
    X, y = make_world()

    with tempfile.TemporaryDirectory() as td:
        a_dir = Path(td) / "continuous"
        b_dir = Path(td) / "interrupted"

        out_a, params_a, eng_a = run_continuous(a_dir, order)
        out_b, params_b, eng_b, loaded, resumed_step = run_interrupted(b_dir, order)

        s.check("snapshot was found and loaded", loaded, f"resumed at step {resumed_step}")
        s.check("interruption resumed at the saved step", resumed_step == 8, resumed_step)

        s.check("same number of optimiser steps", out_a["global_step"] == out_b["global_step"],
                f"{out_a['global_step']} vs {out_b['global_step']}")
        s.check("same best validation loss",
                abs(out_a["best_val_loss"] - out_b["best_val_loss"]) < 1e-6,
                f"{out_a['best_val_loss']:.10f} vs {out_b['best_val_loss']:.10f}")
        s.check("same best step", out_a["best_step"] == out_b["best_step"],
                f"{out_a['best_step']} vs {out_b['best_step']}")

        n = min(len(out_a["history"]), len(out_b["history"]))
        hd = max(abs(out_a["history"][i] - out_b["history"][i]) for i in range(n))
        s.check("training loss sequence identical", hd < 1e-6,
                f"max |delta| = {hd:.3e} over {n} steps")

        pd = max(float((params_a[k] - params_b[k]).abs().max()) for k in params_a)
        s.check("final parameters identical", pd < 1e-6, f"max |delta| = {pd:.3e}")

        lr_a = eng_a.optimizer.param_groups[0]["lr"]
        lr_b = eng_b.optimizer.param_groups[0]["lr"]
        s.check("learning rate identical", abs(lr_a - lr_b) < 1e-12, f"{lr_a} vs {lr_b}")

        # the two runs must have produced the same number of evaluations
        s.check("same evaluation count", out_a["evaluations"] == out_b["evaluations"],
                f"{out_a['evaluations']} vs {out_b['evaluations']}")
        s.check("C0-4 history recorded every evaluation",
                len(eng_a.state.ctrl_history) == out_a["evaluations"],
                len(eng_a.state.ctrl_history))

    # ---- C0-4 arithmetic against hand-computed values -------------------
    diag = control_diagnostics({"SPK_101": (0.2, 100, 1.0, 100),
                                "SPK_102": (0.6, 300, 3.0, 300)})
    s.check("C0-4 keeps real speaker ids", diag["speakers"] == ["SPK_101", "SPK_102"],
            diag["speakers"])
    s.check("C0-4 macro WER is equal-weight over controls",
            abs(diag["macro_wer_equal_weight"] - 0.4) < 1e-12, diag["macro_wer_equal_weight"])
    s.check("C0-4 loss is token-weighted, not speaker-averaged",
            abs(diag["token_weighted_loss"] - (1.0 * 100 + 3.0 * 300) / 400) < 1e-12,
            diag["token_weighted_loss"])
    s.check("C0-4 token-weighted loss differs from the equal-weight mean",
            abs(diag["token_weighted_loss"] - 2.0) > 1e-9,
            f"{diag['token_weighted_loss']:.4f} vs naive 2.0")
    s.check("C0-4 total token count", diag["total_target_tokens"] == 400,
            diag["total_target_tokens"])

    payload = {"schema_version": "1.0", "suite_name": "c0_trainer_selftest",
               "purpose": "CPU interruption/resume equivalence for the Gate C trainer",
               "n_tests": len(s.tests),
               "n_passed": sum(1 for t in s.tests if t["passed"]),
               "all_passed": all(t["passed"] for t in s.tests),
               "tests": s.tests}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps({"out": args.out, "tests": f"{payload['n_passed']}/{payload['n_tests']}",
                      "all_passed": payload["all_passed"],
                      "failed": [t["name"] for t in s.tests if not t["passed"]]}, indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
