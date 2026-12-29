"""CPU prechecks for the Table 2A r10-L40S fp16 medium-LoRA fallback scripts."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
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
    for d in ("0.0", "3.0", "5.0"):
        met[d] = {
            "patient": {"macro_speaker_wer": 0.4, "macro_speaker_cer": 0.3,
                         "S_pp": 40.0, "D_pp": 1.0, "I_pp": 2.0,
                         "exact_acc": 0.5, "empty_rate": 0.0,
                         "multi_ins_rate": 0.01, "ins_any_rate": 0.02,
                         "repeat_loop_rate": 0.0},
            "control": {"macro_speaker_wer": 0.05, "macro_speaker_cer": 0.02},
        }
    return {"family": family, "model_id": model, "mode": mode, "fold": fold,
            "hardware": hardware, "precision": "fp16", "total_params": 100,
            "trainable_params": 10, "trainable_pct": 10.0, "val_loss": 1.0,
            "peak_vram_mb": 1000, "elapsed_s": 10.0, "best_step": 1,
            "final_step": 2, "decoding_mode": "greedy", "metrics_by_delta": met}


def test_builder_merges_16_existing_plus_2_l40s_units(tmp_path):
    units = tmp_path / "units"
    units.mkdir()
    for family, model, mode, hardware in EXPECTED:
        for fold in ("fold_05", "fold_08"):
            d = _unit(family, model, mode, fold, hardware)
            name = f"table2a_{family}_{model.replace('/', '__')}_{fold}_{mode}.json"
            (units / name).write_text(json.dumps(d), encoding="utf-8")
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


def test_runner_check_only_uses_locked_recipe_and_two_folds(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    r = subprocess.run([sys.executable, str(RUNNER), "--mode", "check",
                        "--existing-root", str(existing),
                        "--out-dir", str(tmp_path / "out"),
                        "--model-id", "openai/whisper-medium.en",
                        "--manifest", "m", "--fold-csv", "f",
                        "--bundle-sha-json", "b", "--audio-root", "a",
                        "--reserved", "r"], capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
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
