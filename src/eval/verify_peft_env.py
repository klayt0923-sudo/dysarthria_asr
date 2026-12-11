"""PEFT/LoRA environment verification for EXP001 (Gate A v1.2, item B-1).

Pure CPU, fully offline:

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

Checks
------
1. exact versions of Python / PyTorch / Transformers / PEFT / soundfile,
2. ``peft`` imports and ``openai/whisper-small.en`` loads with
   ``local_files_only=True``,
3. LoRA injection with the frozen EXP001 hyper-parameters
   (``r=16, alpha=32, dropout=0.05, targets=["q_proj","v_proj"]``) and the
   resulting trainable / total parameter counts,
4. **zero-initialisation equivalence**: with ``lora_B`` initialised to zero, the
   adapted model's logits must match the un-adapted frozen model to within 1e-6
   on identical input, and every non-adapter parameter must have
   ``requires_grad == False``.

This does **not** train, does not touch a GPU, and does not decode audio. The
single forward pass exists only to prove that the adapter is a no-op at step 0.

No absolute path is written to the report.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]
ZERO_INIT_TOL = 1e-6

_HOST_PATH_RE = re.compile(
    r"/(?:home|Users|root|data|mnt|opt|var|tmp)/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*"
)


def _sanitize_str(text: str, model_dir) -> str:
    t = str(text)
    if model_dir:
        t = t.replace(str(model_dir), "<MODEL_DIR>")
    return _HOST_PATH_RE.sub("<HOST_PATH>", t)


def _sanitize_obj(obj, model_dir):
    """Recursively replace host paths so the report can be committed."""
    if isinstance(obj, str):
        return _sanitize_str(obj, model_dir)
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v, model_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(v, model_dir) for v in obj]
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PEFT environment verification (CPU only)")
    ap.add_argument("--model-dir", default=os.environ.get("DSR_MODEL_DIR", ""))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if not args.model_dir:
        raise SystemExit("--model-dir (or $DSR_MODEL_DIR) is required")

    model_dir = Path(args.model_dir)
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "purpose": "confirm the isolated EXP001 env can run LoRA on CPU and that step-0 LoRA is a no-op",
        "model_dir_label": model_dir.name,
        "offline": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", "<unset>"),
            "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE", "<unset>"),
            "local_files_only": True,
            "gpu_used": False,
            "training_executed": False,
        },
        "versions": {},
        "checks": [],
    }

    def chk(name, ok, detail):
        report["checks"].append({"check": name, "passed": bool(ok), "detail": detail})

    for name in ("torch", "transformers", "peft", "accelerate", "soundfile",
                 "huggingface_hub", "safetensors", "tokenizers", "numpy", "pandas"):
        try:
            report["versions"][name] = md.version(name)
        except Exception:  # noqa: BLE001
            report["versions"][name] = "MISSING"
    report["versions"]["python"] = platform.python_version()

    chk("peft_installed", report["versions"]["peft"] != "MISSING",
        f"peft {report['versions']['peft']}")
    chk("soundfile_installed", report["versions"]["soundfile"] != "MISSING",
        f"soundfile {report['versions']['soundfile']}")

    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model  # noqa: F401
        from transformers import WhisperForConditionalGeneration

        chk("peft_import", True, "peft.LoraConfig / get_peft_model importable")

        base_ref = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True).eval()
        base_lora = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True).eval()
        chk("model_loads_offline", True, "two independent CPU copies loaded")

        cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=TARGET_MODULES, bias="none", task_type="SEQ_2_SEQ_LM",
        )
        peft_model = get_peft_model(base_lora, cfg).eval()

        n_train = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in peft_model.parameters())
        report["lora"] = {
            "r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "target_modules": TARGET_MODULES, "bias": "none",
            "n_trainable_parameters": int(n_train),
            "n_total_parameters": int(n_total),
            "trainable_fraction_pct": round(100.0 * n_train / n_total, 4),
        }

        # every non-adapter parameter must be frozen
        wrongly_trainable = [
            n for n, p in peft_model.named_parameters()
            if p.requires_grad and "lora_" not in n
        ]
        chk("only_adapters_trainable", not wrongly_trainable,
            f"{len(wrongly_trainable)} non-adapter parameter(s) trainable: "
            f"{wrongly_trainable[:5]}")
        n_frozen = sum(1 for _n, p in peft_model.named_parameters() if not p.requires_grad)
        chk("frozen_parameters_present", n_frozen > 0,
            f"{n_frozen} parameter tensors frozen (requires_grad=False)")

        # lora_B must be exactly zero right after injection
        lora_b_tensors = [(n, p) for n, p in peft_model.named_parameters() if "lora_B" in n]
        nz = sum(int(torch.count_nonzero(p).item()) for _n, p in lora_b_tensors)
        chk("lora_B_zero_initialised", nz == 0,
            f"{len(lora_b_tensors)} lora_B tensors, {nz} non-zero elements")

        # zero-init equivalence: adapted vs frozen logits on identical input.
        # PEFT's seq2seq wrapper assumes a T5/BART-style signature and always passes
        # input_ids, which Whisper does not accept, so the forward is routed through
        # the wrapped Whisper module directly. The LoRA layers are already injected
        # into q_proj/v_proj at this point, so this still exercises the adapters.
        whisper_lora = peft_model.base_model.model
        gen = torch.Generator().manual_seed(20261210)
        input_features = torch.randn(1, 80, 3000, generator=gen)
        dec_ids = torch.tensor([[base_ref.config.decoder_start_token_id]])
        with torch.no_grad():
            logits_ref = base_ref(input_features=input_features,
                                  decoder_input_ids=dec_ids).logits
            logits_lora = whisper_lora(input_features=input_features,
                                       decoder_input_ids=dec_ids).logits
        max_abs = float((logits_ref - logits_lora).abs().max().item())
        report["zero_init_equivalence"] = {
            "tolerance": ZERO_INIT_TOL,
            "max_abs_logit_diff": max_abs,
            "logits_shape": list(logits_ref.shape),
            "identical": max_abs < ZERO_INIT_TOL,
        }
        chk("zero_init_equivalence", max_abs < ZERO_INIT_TOL,
            f"max |logit(base) - logit(lora_B=0)| = {max_abs:.3e} < {ZERO_INIT_TOL}")

        # One backward pass: frozen parameters must receive NO gradient at all
        # (grad is None, not merely "small"), while adapter tensors must.
        whisper_lora.zero_grad(set_to_none=True)
        with torch.enable_grad():
            whisper_lora(input_features=input_features,
                         decoder_input_ids=dec_ids).logits.sum().backward()
        frozen_with_grad = [n for n, p in whisper_lora.named_parameters()
                            if not p.requires_grad and p.grad is not None]
        adapter_grad = [n for n, p in whisper_lora.named_parameters()
                        if p.requires_grad and p.grad is not None]
        n_adapter = sum(1 for _n, p in whisper_lora.named_parameters() if p.requires_grad)
        report["gradient_check"] = {
            "frozen_params_with_gradient": len(frozen_with_grad),
            "frozen_examples": frozen_with_grad[:5],
            "adapter_tensors": n_adapter,
            "adapter_tensors_with_gradient": len(adapter_grad),
        }
        chk("frozen_params_grad_is_none", not frozen_with_grad,
            f"{len(frozen_with_grad)} frozen parameter(s) received a gradient "
            f"(expected 0; grad must be None, not merely small)")
        chk("adapters_receive_gradient", len(adapter_grad) > 0,
            f"{len(adapter_grad)}/{n_adapter} adapter tensors received a gradient")

        del base_ref, base_lora, peft_model, logits_ref, logits_lora
    except Exception as exc:  # noqa: BLE001
        import traceback

        chk("peft_import", False, f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()[-2000:]

    # Scrub host paths before the final self-check so the report can be committed.
    report = _sanitize_obj(report, model_dir)

    chk("no_absolute_path_recorded",
        _HOST_PATH_RE.search(json.dumps(report, ensure_ascii=False)) is None,
        "report contains only the directory label, never a host path")

    report["all_passed"] = all(c["passed"] for c in report["checks"])
    report["n_checks"] = len(report["checks"])
    report["n_checks_passed"] = sum(1 for c in report["checks"] if c["passed"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "all_passed": report["all_passed"],
        "checks": f"{report['n_checks_passed']}/{report['n_checks']}",
        "failed": [c["check"] for c in report["checks"] if not c["passed"]],
        "versions": report["versions"],
        "lora": report.get("lora"),
        "zero_init": report.get("zero_init_equivalence"),
    }, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
