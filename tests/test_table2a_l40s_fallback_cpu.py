"""CPU prechecks for the Table 2A r10-L40S fp16 medium-LoRA fallback scripts."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCRIPT = REPO / "scripts/build_table2a_report.py"
RUNNER = REPO / "scripts/run_table2a_medium_l40s.py"

EXPECTED = [
    ("whisper", "openai/whisper-base.en", "zs", "Kaggle-T4"),
    ("whisper", "openai/whisper-base.en", "lora", "Kaggle-T4"),
    ("whisper", "openai/whisper-small.en", "zs", "Kaggle-T4"),
    ("whisper", "openai/whisper-small.en", "lora", "Kaggle-T4"),
    ("whisper", "openai/whisper-medium.en", "zs", "Kaggle-T4"),
    ("whisper", "openai/whisper-medium.en", "lora", "r10-L40S-fp16"),
    ("ctc", "facebook/wav2vec2-base-960h", "ft", "Kaggle-T4"),
    ("ctc", "facebook/hubert-base-ls960", "ft", "Kaggle-T4"),
    ("ctc", "microsoft/wavlm-base-plus", "ft", "Kaggle-T4"),
]


def _unit(family, model, mode, fold, hardware):
    met = {}
    for d in (("0.0", "3.0", "5.0") if family == "whisper" else ("0.0",)):
        met[d] = {
            "patient": {"macro_speaker_wer": 0.4, "macro_speaker_cer": 0.3,
                         "S_pp": 40.0, "D_pp": 1.0, "I_pp": 2.0,
                         "exact_acc": 0.5, "empty_rate": 0.0,
                         "multi_ins_rate": 0.01, "ins_any_rate": 0.02,
                         "repeat_loop_rate": 0.0},
            "control": {"macro_speaker_wer": 0.05, "macro_speaker_cer": 0.02},
        }
    flat = {}
    for d, entry in met.items():
        for c in ("patient", "control"):
            entry[c].update(n_utterances=1020, n_speakers=2)
            for m in ("wer", "cer"):
                flat[f"{c}_{m}_delta{int(float(d))}"] = entry[c]["macro_speaker_" + m]
    new = hardware == "r10-L40S-fp16"
    return {**flat, "seed": 42, "bundle_sha256": "a" * 64, "family": family, "model_id": model, "mode": mode, "fold": fold,
            "hardware": hardware, "precision": "fp16",
            "total_params": 772507648 if new else 100,
            "trainable_params": 8650752 if new else 10,
            "trainable_pct": round(865075200 / 772507648, 4) if new else 10.0, "val_loss": 1.0,
            "peak_vram_mb": 1000, "elapsed_s": 10.0, "best_step": 365 if new else 1,
            "final_step": 1825 if new else 2,
            "decoding_mode": "greedy_generate64_eos_bias" if family == "whisper" else "greedy_ctc",
            "metrics_by_delta": met}


def test_builder_merges_16_existing_plus_2_l40s_units(tmp_path):
    units = tmp_path / "units"
    units.mkdir()
    for family, model, mode, hardware in EXPECTED:
        for fold in ("fold_05", "fold_08"):
            d = _unit(family, model, mode, fold, hardware)
            name = f"table2a_{family}_{model.replace('/', '__')}_{fold}_{mode}.json"
            (units / name).write_text(json.dumps(d), encoding="utf-8")
    before = {p: p.read_bytes() for p in units.glob("*.json")}
    rep = tmp_path / "reports"
    r = subprocess.run([sys.executable, str(SCRIPT), "--data-root", str(units),
                        "--report-dir", str(rep), "--check-only"],
                       capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    assert out["units_found"] == 18 and out["pending"] == 0
    assert out["hardware"] == "mixed: Kaggle-T4 + r10-L40S-fp16"
    r = subprocess.run([sys.executable, str(SCRIPT), "--data-root", str(units),
                        "--report-dir", str(rep)], capture_output=True, text=True, check=True)
    d = json.loads((rep / "table2a_kaggle_2fold.json").read_text(encoding="utf-8"))
    assert d["units_found"] == 18 and len(d["table_rows"]) == 9
    lora = next(x for x in d["table_rows"]
                if x["model_id"] == "openai/whisper-medium.en" and x["mode"] == "lora")
    assert lora["hardware"] == "r10-L40S-fp16"
    assert d["hardware_breakdown"]["Kaggle-T4"] == 8
    assert d["hardware_breakdown"]["r10-L40S-fp16"] == 1
    assert d["unit_hardware_breakdown"] == {"Kaggle-T4": 16, "r10-L40S-fp16": 2}
    assert all(p.read_bytes() == b for p, b in before.items())
    p = next(units.glob("*medium.en_fold_08_lora.json"))
    check = [sys.executable, str(SCRIPT), "--data-root", str(units), "--check-only"]
    for bad in ({"seed": 7}, {"precision": "bf16"}, {"decoding_mode": "unsupported_decoder"},
                {"patient_wer_delta3": 0.99}, {"bundle_sha256": "b" * 64}, {"final_step": 731}):
        p.write_text(json.dumps({**json.loads(before[p]), **bad}))
        assert subprocess.run(check, capture_output=True).returncode != 0
    p.write_text("{")
    assert subprocess.run(check, capture_output=True).returncode != 0
    p.unlink()
    assert subprocess.run(check, capture_output=True).returncode != 0


def test_runner_check_only_uses_locked_recipe_and_two_folds(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    r = subprocess.run([sys.executable, str(RUNNER), "--mode", "check",
                        "--existing-root", str(existing),
                        "--out-dir", str(tmp_path / "out"),
                        "--model-id", "openai/whisper-medium.en",
                        "--manifest", "m", "--fold-csv", "f",
                        "--bundle-sha-json", "b", "--audio-root", "a",
                        "--reserved", "r"], capture_output=True, text=True)
    assert r.returncode != 0  # empty directories and placeholder whitelists cannot PASS
    from scripts import run_table2a_medium_l40s as runner
    from unittest.mock import patch
    from contextlib import redirect_stdout
    import io
    buf = io.StringIO()
    with patch.object(runner, "validate_args"), patch.object(runner, "preflight", return_value={}), redirect_stdout(buf):
        assert runner.main(["--mode", "check", "--out-dir", str(tmp_path/"out")]) == 0
    out = json.loads(buf.getvalue())
    assert out["status"] == "CHECK_ONLY_PASS"
    assert out["folds"] == ["fold_05", "fold_08"]
    assert out["precision"] == "fp16" and out["hardware"] == "r10-L40S-fp16"
    assert out["micro_batch"] == 2 and out["grad_accum"] == 8
    assert out["effective_batch"] == 16 and out["eos_deltas"] == [0, 3, 5]
    assert out["max_epochs"] == 10 and out["patience"] == 4 and out["seed"] == 42
    assert len(out["planned_commands"]) == 2
    for cmd in out["planned_commands"]:
        s = " ".join(cmd)
        assert "--precision fp16" in s and "--mode lora" in s
        assert "--micro-batch 2 --grad-accum 8" in s
        assert "--grad-checkpointing" in s
        assert "--eos-deltas 0,3,5" in s
        assert "--head-lr 1e-4" in s and "--backbone-lr 3e-5" in s


def test_unrelated_lora_is_not_a_checkpoint(tmp_path):
    from scripts import run_table2a_medium_l40s as r
    (tmp_path / "table2a_whisper_openai__whisper-small.en_fold_05_lora.json").write_text("{}")
    assert r.unit_json(tmp_path, "fold_05") is None
