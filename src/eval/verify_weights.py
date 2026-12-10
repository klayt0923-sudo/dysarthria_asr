"""Offline weight verification for the EXP001 base model (Gate A item 9).

Runs **pure CPU, fully offline**:

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

and

1. hashes every file in the staged model directory,
2. verifies the weight file against the pinned LFS SHA256,
3. verifies the whole directory against a ``sha256sum`` manifest when supplied,
4. loads ``WhisperProcessor`` and ``WhisperForConditionalGeneration`` with
   ``local_files_only=True`` and confirms they instantiate on CPU,
5. records the exact library versions.

It performs **no forward pass, no decoding and no training** — loading weights is
not a Smoke run.

Privacy/portability: the report records only the directory *label*, never the
absolute host path (``scripts/guard_commit.py`` blocks host paths as errors).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

PINNED_REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"
PINNED_WEIGHTS_SHA256 = "6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066"
PINNED_WEIGHTS_BYTES = 966992008
MODEL_ID = "openai/whisper-small.en"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def parse_sums(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline Whisper weight verification")
    ap.add_argument("--model-dir", default=os.environ.get("DSR_MODEL_DIR", ""),
                    help="staged model directory (absolute path is used but never recorded)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sums-file", default=None)
    ap.add_argument("--revision", default=PINNED_REVISION)
    ap.add_argument("--expect-weights-sha256", default=PINNED_WEIGHTS_SHA256)
    args = ap.parse_args(argv)

    if not args.model_dir:
        raise SystemExit("--model-dir (or $DSR_MODEL_DIR) is required")

    model_dir = Path(args.model_dir)
    label = model_dir.name
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "model_dir_label": label,
        "pinned_revision": args.revision,
        "pinned_weights_sha256": args.expect_weights_sha256,
        "pinned_weights_bytes": PINNED_WEIGHTS_BYTES,
        "offline": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", "<unset>"),
            "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE", "<unset>"),
            "local_files_only": True,
            "gpu_used": False,
            "forward_pass_executed": False,
        },
        "versions": {},
        "files": [],
        "checks": [],
    }

    for name in ("transformers", "torch", "peft", "huggingface_hub", "tokenizers", "safetensors"):
        try:
            report["versions"][name] = md.version(name)
        except Exception:  # noqa: BLE001
            report["versions"][name] = "MISSING"
    report["versions"]["python"] = platform.python_version()

    def chk(name, ok, detail):
        report["checks"].append({"check": name, "passed": bool(ok), "detail": detail})

    chk("model_dir_exists", model_dir.is_dir(), f"directory '{label}' present")

    # ---- 1. per-file hashes ------------------------------------------------
    files = sorted(p for p in model_dir.iterdir() if p.is_file())
    for p in files:
        digest = sha256_file(p)
        entry = {"name": p.name, "bytes": p.stat().st_size, "sha256": digest}
        if p.name == "model.safetensors":
            entry["expected_sha256"] = args.expect_weights_sha256
            entry["sha256_matches_pinned"] = (digest == args.expect_weights_sha256)
        report["files"].append(entry)

    weights = next((f for f in report["files"] if f["name"] == "model.safetensors"), None)
    chk("weights_present", weights is not None, "model.safetensors found")
    if weights:
        chk("weights_bytes", weights["bytes"] == PINNED_WEIGHTS_BYTES,
            f"{weights['bytes']} bytes (pinned {PINNED_WEIGHTS_BYTES})")
        chk("weights_sha256", weights["sha256"] == args.expect_weights_sha256,
            f"{weights['sha256']} (pinned {args.expect_weights_sha256})")

    # ---- 2. sha256sum manifest --------------------------------------------
    if args.sums_file and Path(args.sums_file).is_file():
        expected = parse_sums(Path(args.sums_file))
        got = {f["name"]: f["sha256"] for f in report["files"]}
        bad = [n for n, h in expected.items() if n in got and got[n] != h]
        missing = [n for n in expected if n not in got]
        chk("sha256sum_manifest", not bad and not missing,
            f"{len(expected)} entries verified, {len(bad)} mismatched, {len(missing)} missing")
        report["sums_file_label"] = Path(args.sums_file).name
        report["sums_manifest_entries"] = len(expected)
    else:
        chk("sha256sum_manifest", True, "no manifest supplied; per-file hashes recorded instead")

    # ---- 3. offline load ---------------------------------------------------
    try:
        import torch  # noqa: F401
        from transformers import (WhisperForConditionalGeneration,
                                  WhisperProcessor)

        proc = WhisperProcessor.from_pretrained(str(model_dir), local_files_only=True)
        chk("processor_loads_offline", True,
            f"feature_extractor={type(proc.feature_extractor).__name__}, "
            f"tokenizer={type(proc.tokenizer).__name__}")
        report["processor"] = {
            "feature_extractor": type(proc.feature_extractor).__name__,
            "tokenizer": type(proc.tokenizer).__name__,
            "vocab_size": getattr(proc.tokenizer, "vocab_size", None),
            "sampling_rate": getattr(proc.feature_extractor, "sampling_rate", None),
            "n_mels": getattr(proc.feature_extractor, "feature_size", None),
        }

        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True)
        n_params = sum(p.numel() for p in model.parameters())
        device = str(next(model.parameters()).device)
        chk("model_loads_offline", True,
            f"{type(model).__name__} with {n_params:,} parameters on {device}")
        chk("model_on_cpu", device == "cpu", f"device={device}")
        report["model"] = {
            "class": type(model).__name__,
            "n_parameters": int(n_params),
            "n_parameters_millions": round(n_params / 1e6, 3),
            "device": device,
            "dtype": str(next(model.parameters()).dtype),
            "config": {
                "d_model": getattr(model.config, "d_model", None),
                "encoder_layers": getattr(model.config, "encoder_layers", None),
                "decoder_layers": getattr(model.config, "decoder_layers", None),
                "num_mel_bins": getattr(model.config, "num_mel_bins", None),
                "vocab_size": getattr(model.config, "vocab_size", None),
                "max_source_positions": getattr(model.config, "max_source_positions", None),
            },
        }
    except Exception as exc:  # noqa: BLE001
        chk("processor_loads_offline", False, f"{type(exc).__name__}: {exc}")
        chk("model_loads_offline", False, "not attempted")
        chk("model_on_cpu", False, "not attempted")

    chk("no_absolute_path_recorded",
        "/" not in json.dumps(report, ensure_ascii=False).replace("openai/whisper-small.en", ""),
        "the report contains only the directory label, never a host path")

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
        "weights_sha256": (weights or {}).get("sha256"),
        "versions": report["versions"],
    }, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
