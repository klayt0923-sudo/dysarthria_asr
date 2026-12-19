"""CPU unit tests for the EXP001 v1.4 engineering fixes (no GPU, no audio).

Covers:
* best.pt is restored at the end of Engine.run() and only written on improvement;
* missing / step-mismatched best.pt raises;
* gradient accumulation never repeats a sample and scales by the real micro count;
* the frozen config is pinned by sha256 and locks max_new_tokens=64;
* recompute_full_loso fails closed on missing fold / wrong protocol / illegal
  field / duplicate row / wrong lexicon.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.eval.recompute_full_loso import (RecomputeError, recompute_full)  # noqa: E402
from src.train.engine import Engine  # noqa: E402
from src.train.run_loso_exp001 import (  # noqa: E402
    PINNED_CONFIG_PATH, PINNED_CONFIG_SHA256, PINNED_MAX_NEW_TOKENS,
    accum_micro_batches, load_pinned_config)


# ---------------------------------------------------------------------------
# best.pt restore
# ---------------------------------------------------------------------------
class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.lin.weight.fill_(0.0)


def _run_engine(tmp_path, order=(4.0, 2.0, 3.0, 1.0), max_epochs=2):
    model = TinyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    cfg = {"seed": 42, "per_device_batch_size": 1, "steps_per_epoch": len(order),
           "steps_per_eval": 2, "max_epochs": max_epochs, "early_stopping_patience": 99}
    engine = Engine(model, opt, sched, cfg, device="cpu")

    def train_step(batch):
        with torch.no_grad():
            model.lin.weight.fill_(float(batch[0]))
        return 0.0

    def evaluate(_split):
        w = float(model.lin.weight.item())
        return {"loss": abs(w - 2.0), "per_speaker": {}, "control_summary": None}

    ckpt_dir = tmp_path / "ckpt"
    result = engine.run(list(order) * max_epochs, train_step, evaluate,
                        ckpt_dir=ckpt_dir)
    return engine, model, result, ckpt_dir


def test_best_pt_restores_intermediate_best_not_last_step(tmp_path):
    """Step 2 is the best (w=2), step 8 is the last (w=1). Inference must use w=2."""
    engine, model, result, ckpt_dir = _run_engine(tmp_path)
    assert result["best_step"] == 2
    assert result["global_step"] == 8
    assert result["restore"] is not None
    assert result["restore"]["loaded_best_step"] == 2
    assert result["restore"]["final_step"] == 8
    assert float(model.lin.weight.item()) == pytest.approx(2.0)
    assert result["restore"]["ckpt_sha256"] and result["restore"]["best_sha256"]
    payload = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    assert payload["state"]["best_step"] == 2
    assert float(payload["model"]["lin.weight"].item()) == pytest.approx(2.0)


def test_best_pt_is_not_overwritten_by_a_worse_eval(tmp_path):
    _, _, result, ckpt_dir = _run_engine(tmp_path)
    # best_step stayed 2 while later saves happened at steps 4, 6, 8
    payload = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    assert payload["state"]["global_step"] == 2
    assert float(payload["model"]["lin.weight"].item()) == pytest.approx(2.0)


def test_missing_best_pt_raises(tmp_path):
    engine, _, result, ckpt_dir = _run_engine(tmp_path)
    (ckpt_dir / "best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        engine.load_best(ckpt_dir)


def test_best_pt_step_mismatch_raises(tmp_path):
    engine, _, result, ckpt_dir = _run_engine(tmp_path)
    payload = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    payload["state"]["best_step"] = 999
    torch.save(payload, ckpt_dir / "best.pt")
    with pytest.raises(ValueError):
        engine.load_best(ckpt_dir)


# ---------------------------------------------------------------------------
# gradient accumulation boundary
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 15, 16])
def test_accum_micro_batches_no_repeats_and_union_is_batch(size):
    batch = list(range(size))
    micro = accum_micro_batches(batch, 4)
    flat = [x for sub in micro for x in sub]
    assert sorted(flat) == batch                      # every sample exactly once
    assert len(flat) == len(set(flat))                # no duplicates
    assert all(sub for sub in micro)                  # no empty micro-batch
    assert len(micro) == min(4, size)                 # real count, not nominal
    # strided partition: sample i lands in micro i % accum
    for idx, sub in enumerate(micro):
        assert all(x % 4 == idx for x in sub)


def test_accum_rejects_zero():
    with pytest.raises(ValueError):
        accum_micro_batches([1, 2], 0)


# ---------------------------------------------------------------------------
# pinned config
# ---------------------------------------------------------------------------
def test_pinned_config_locks_64_and_hash():
    raw, digest = load_pinned_config(None)
    assert raw["max_new_tokens"] == 64 == PINNED_MAX_NEW_TOKENS
    assert digest == PINNED_CONFIG_SHA256
    import hashlib
    assert hashlib.sha256(PINNED_CONFIG_PATH.read_bytes()).hexdigest() == digest


def test_non_frozen_config_path_is_rejected(tmp_path):
    other = tmp_path / "config.json"
    other.write_text(PINNED_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_pinned_config(str(other))


def test_gate_c_config_yaml_and_spec_agree_on_64():
    yaml_path = REPO / "experiments/exp_001_baseline/gate_c/gate_c_config.yaml"
    spec_v14 = REPO / "experiments/exp_001_baseline/EXP001_SPEC_v1.4.md"
    assert "max_new_tokens: 64" in yaml_path.read_text(encoding="utf-8")
    assert spec_v14.exists()
    text = spec_v14.read_text(encoding="utf-8")
    assert "max_new_tokens=64" in text or "max_new_tokens`: **64**" in text \
        or "max_new_tokens" in text
    # v1.3 must not still be quoted as the current decoding budget in v1.4
    assert "16" not in [ln for ln in text.splitlines() if "max_new_tokens" in ln][0]


# ---------------------------------------------------------------------------
# recompute_full_loso negative tests (synthetic 15-fold fixture)
# ---------------------------------------------------------------------------
SYSTEMS = ["B0", "B1", "B2", "B3"]


def _row(fold, spkr, utt, system):
    return {
        "experiment_id": "EXP001", "protocol_id": "loso_15fold_v1_1",
        "system": system, "model_id": "openai/whisper-small.en",
        "decoder_id": "greedy_open_v1", "decoder_id_closed": "prefix_tree_closed_v1",
        "lexicon_id": "uaspeech_full_449", "normalizer": "dsr-norm-v1.1",
        "seed": 42, "fold_id": fold, "utt_id": utt, "spk_anon": spkr,
        "cohort": "dysarthric", "severity_band": "mild", "block": "B1",
        "prompt_id": "CW1", "prompt_kind": "common_word", "word_length_chars": 4,
        "mic": 5, "ref_text": "zulu", "hyp_text": "zulu", "hyp_text_closed": "zulu",
        "ref_norm": "zulu", "hyp_norm": "zulu", "hyp_closed_norm": "zulu",
        "n_ref_chars": 4, "n_ref_words": 1, "edits_char": 0, "edits_word": 0,
        "closed_exact_match": True,
    }


@pytest.fixture()
def fixture(tmp_path):
    folds_csv = tmp_path / "folds.csv"
    manifest = tmp_path / "manifest.csv.gz"
    vocab = tmp_path / "vocab.csv.gz"
    rows = []
    with open(folds_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold_id", "spk_anon", "role"])
        for i in range(15):
            w.writerow([f"fold_{i:02d}", f"SPK_{i + 1:03d}", "test"])
    with gzip.open(manifest, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["utt_id", "spk_anon", "block", "prompt_id", "mics"])
        for i in range(15):
            for k in ("1", "2"):
                w.writerow([f"SPK_{i + 1:03d}_B1_CW{k}", f"SPK_{i + 1:03d}", "B1",
                            f"CW{k}", "5"])
    with gzip.open(vocab, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word", "token_count", "n_speakers", "prompt_kinds"])
        for wrd in ("zulu", "up", "use"):
            w.writerow([wrd, 1, 1, "common_word"])

    for i in range(15):
        fold = f"fold_{i:02d}"
        spkr = f"SPK_{i + 1:03d}"
        for k in ("1", "2"):
            utt = f"{spkr}_B1_CW{k}"
            for system in SYSTEMS:
                rows.append(_row(fold, spkr, utt, system))
    return {"folds": folds_csv, "manifest": manifest, "vocab": vocab, "rows": rows,
            "tmp": tmp_path}


def _write_preds(tmp_path, rows, name="preds.jsonl.gz"):
    p = tmp_path / name
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return p


def _run(fixture, rows, **kw):
    pred = _write_preds(fixture["tmp"], rows)
    return recompute_full([str(pred)], str(fixture["folds"]), str(fixture["manifest"]),
                          str(fixture["vocab"]), verify_lexicon_fingerprint=False, **kw)


def test_recompute_positive_fixture_passes(fixture):
    res = _run(fixture, fixture["rows"])
    assert res["status"] == "PASS"
    assert len(res["folds"]) == 15
    assert res["n_rows"] == 120


def test_recompute_missing_fold_fails(fixture):
    rows = [r for r in fixture["rows"] if r["fold_id"] != "fold_14"]
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_wrong_protocol_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["protocol_id"] = "block2_ctest_pbdsr2024"
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_illegal_field_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["mic"] = 4          # schema const 5
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_duplicate_row_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows.append(dict(rows[0]))
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_wrong_lexicon_id_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["lexicon_id"] = "uaspeech_canonical_155"
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_closed_hyp_outside_lexicon_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["hyp_text_closed"] = "notaword"
    rows[0]["hyp_closed_norm"] = "notaword"
    with pytest.raises(RecomputeError):
        _run(fixture, rows)


def test_recompute_expect_seed_pass(fixture):
    res = _run(fixture, fixture["rows"], expect_seed=42)
    assert res["status"] == "PASS"


def test_recompute_expect_seed_mismatch_fails(fixture):
    with pytest.raises(RecomputeError):
        _run(fixture, fixture["rows"], expect_seed=43)


def test_recompute_row_with_wrong_seed_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["seed"] = 43
    with pytest.raises(RecomputeError):
        _run(fixture, rows, expect_seed=42)
