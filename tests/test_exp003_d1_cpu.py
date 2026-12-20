"""CPU tests for the EXP003 v0.3 D1 runner (tiny Whisper, no audio, no GPU).

Hard assertions requested by the v0.3 audit:
  (1) default budget == 162,000 s
  (2) a 10 s budget with 6 s consumed leaves 4 s after a restart
  (3) a normal V5 (dense) router is not flagged as collapsed
  (4) a simulated training exception returns a non-zero exit code
  (5) a Block-2 reserved recording entering train/val raises immediately
  (6) a finished unit is not retrained after a restart
  (7) the simulated flow completes all 14 dev units (fold_05/08 x V0-V6)
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.train import run_exp003_d1 as D1  # noqa: E402
from src.train.engine import Interrupted  # noqa: E402

FOLDS = REPO / "experiments/exp_001_baseline/loso_15fold.csv"
MANIFEST_CSV = REPO / "experiments/exp_000_data_audit/dsr_manifest.csv.gz"
VARIANTS = ["V0", "V1", "V2", "V3", "V4", "V5", "V6"]
DEV_FOLDS = ["fold_05", "fold_08"]


def _tiny_model():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(0)
    cfg = WhisperConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=128,
        pad_token_id=2, eos_token_id=2, bos_token_id=1, decoder_start_token_id=1)
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config.begin_suppress_tokens = None
    model.generation_config.suppress_tokens = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.max_length = 64
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 2
    model.generation_config.decoder_start_token_id = 1
    return model


_WORDS = ["zulu", "up", "use", "vile"]


def _sim_manifest():
    m = {}
    for i in range(8):
        spk = "SPK_901" if i < 4 else "SPK_902"
        m[f"u{i + 1}"] = {"spk_anon": spk, "cohort": "control",
                          "word": _WORDS[i % 4], "mics": "5", "block": "B1"}
    return m


SIM_MANIFEST = _sim_manifest()
SIM_ROLES = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"},
             "fold_08": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}
SIM_TRAIN = ["u1", "u2", "u3", "u4"]
SIM_VAL = ["u5", "u6", "u7", "u8"]

_FEATS = {}


def _feats(u):
    if u not in _FEATS:
        seed = int.from_bytes(hashlib.sha256(u.encode()).digest()[:4], "big")
        g = torch.Generator().manual_seed(seed)
        _FEATS[u] = torch.randn(80, 3000, generator=g) * 3.0
    return _FEATS[u]


def _labels(ids):
    return torch.tensor([[3, 2]] * len(ids), dtype=torch.long)


def _stub_decode(ids):
    return [SIM_MANIFEST[u]["word"] for u in ids]


def _cfg(max_epochs=2):
    cfg, _sha = D1.load_pinned_config()
    c = copy.deepcopy(cfg)
    c["training"]["max_epochs"] = max_epochs
    return c


def _deps(**over):
    calls = {"model": 0}

    def model_factory(variant):
        calls["model"] += 1
        return _tiny_model()

    d = {
        "manifest": SIM_MANIFEST,
        "fold_roles": SIM_ROLES,
        "dev_folds": list(DEV_FOLDS),
        "block2_reserved": set(),
        "model_factory": model_factory,
        "feats_fn": _feats,
        "labels_fn": _labels,
        "decode_factory": lambda model: (lambda ids: _stub_decode(ids)),
        "device": "cpu",
        "expected_base_params": None,
        "model_sha": "simulated",
        "cfg_overrides": {"training": {"max_epochs": 2}},
        "_calls": calls,
    }
    d.update(over)
    return d


def _run_main(deps, out_dir, out_file=None, budget=None):
    argv = ["--out-dir", str(out_dir)]
    if out_file is not None:
        argv += ["--out", str(out_file)]
    if budget is not None:
        argv += ["--budget-seconds", str(budget)]
    return D1.main(argv, deps=deps)


def _report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# config / selection / guards
# ---------------------------------------------------------------------------
def test_config_is_pinned_and_locks_d1():
    cfg, digest = D1.load_pinned_config()
    assert digest == D1.PINNED_CONFIG_SHA256
    assert cfg["protocol"] == "loso_15fold_v1_1"
    assert cfg["training"]["max_new_tokens"] == 64
    assert cfg["loss"]["lambda_bal"] == 0.01 == D1.BALANCE_LAMBDA
    assert cfg["loss"]["balance_variants"] == ["V3", "V4"]
    assert cfg["d1"]["dev_folds"] == DEV_FOLDS
    assert cfg["d1"]["variants"] == VARIANTS
    assert cfg["d1"]["budget_gpu_hours"] == 45.0
    assert cfg["d1"]["budget_seconds"] == 162000


def test_select_dev_folds_seed42_and_26_candidates():
    folds, coverage = D1.select_dev_folds(FOLDS, seed=42)
    assert folds == ["fold_05", "fold_08"]
    assert coverage == 4
    sev = D1.load_val_severity(FOLDS)
    all_folds = sorted(sev)
    best = max(len({b for f in c for b in sev[f].values()})
               for c in itertools.combinations(all_folds, 2))
    cands = [c for c in itertools.combinations(all_folds, 2)
             if len({b for f in c for b in sev[f].values()}) == best]
    assert best == 4 and len(cands) == 26


def test_test_role_and_block2_protocol_are_forbidden():
    roles = D1.load_fold_roles(FOLDS)
    manifest = D1.load_manifest(MANIFEST_CSV)
    with pytest.raises(D1.TestAccessError):
        D1.role_ids(manifest, roles, "fold_05", "test")
    with pytest.raises(D1.TestAccessError):
        D1.guard_protocol("block2_ctest_pbdsr2024")
    assert D1.guard_protocol("loso_15fold_v1_1") is True


def test_block2_reserved_helpers():
    reserved = D1.load_block2_reserved()
    assert ("SPK_001", "B2") in reserved
    assert len(reserved) == 28          # every speaker's B2 is Block-2 test
    m = {"x": {"spk_anon": "SPK_001", "block": "B2", "mics": "5"},
         "y": {"spk_anon": "SPK_001", "block": "B1", "mics": "5"}}
    with pytest.raises(D1.TestAccessError):
        D1.assert_no_block2_leak(["x"], m, reserved)
    roles = {"fold_00": {"SPK_001": "train"}}
    assert D1.role_ids(m, roles, "fold_00", "train", reserved=reserved) == ["y"]


# ---------------------------------------------------------------------------
# (1) default budget == 162,000 s
# ---------------------------------------------------------------------------
def test_hard_assertion_1_default_budget_162000(tmp_path):
    assert D1.D1_BUDGET_SECONDS == 162000.0
    cfg, _sha = D1.load_pinned_config()
    assert cfg["d1"]["budget_seconds"] == 162000
    ledger = D1.BudgetLedger(tmp_path / "budget.json")
    assert ledger.total_seconds == 162000.0
    assert ledger.remaining() == 162000.0


# ---------------------------------------------------------------------------
# (2) 10 s budget, 6 s consumed, restart leaves 4 s
# ---------------------------------------------------------------------------
def test_hard_assertion_2_budget_persists_across_restart(tmp_path):
    path = tmp_path / "d1_budget.json"
    first = D1.BudgetLedger(path, total_seconds=10)
    assert first.remaining() == pytest.approx(10.0)
    first.charge(6.0)
    # simulated restart: a fresh ledger object reads the persisted usage
    second = D1.BudgetLedger(path, total_seconds=10)
    assert second.used_seconds == pytest.approx(6.0)
    assert second.remaining() == pytest.approx(4.0)


def test_budget_exhausted_entry_returns_nonzero(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    D1.atomic_write_json(out / "d1_budget.json",
                         {"used_seconds": 162000.0, "attempts": 1,
                          "total_seconds": 162000.0})
    code = _run_main(_deps(), out, tmp_path / "r.json")
    assert code == 3
    fail = json.loads((out / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "BudgetExceeded"


# ---------------------------------------------------------------------------
# (3) normal V5 dense router is not collapsed
# ---------------------------------------------------------------------------
def test_hard_assertion_3_v5_dense_router_not_collapsed(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2},
                                "d1": {"variants": ["V5"]}})
    out_file = tmp_path / "r.json"
    code = _run_main(deps, tmp_path / "out", out_file)
    assert code == 0
    rep = _report(out_file)
    assert len(rep["runs"]) == 2
    for run in rep["runs"]:
        assert run["variant"] == "V5"
        assert run["router_collapsed"] is False
        stats = run["router_stats"]
        assert stats["dense"] is True
        assert stats["n_experts"] == 4
        assert stats["max_mean_prob"] < 0.85
        assert stats["max_expert_load"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# (4) simulated training exception -> non-zero exit code
# ---------------------------------------------------------------------------
def test_hard_assertion_4_training_exception_nonzero(tmp_path):
    def boom(_variant):
        raise RuntimeError("simulated training failure")

    deps = _deps(model_factory=boom)
    out = tmp_path / "out"
    code = _run_main(deps, out, tmp_path / "r.json")
    assert code != 0
    fail = json.loads((out / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["status"] == "FAILED"
    assert fail["error_type"] == "RuntimeError"
    assert "simulated training failure" in fail["error"]


# ---------------------------------------------------------------------------
# (5) Block-2 reserved recording entering train/val raises immediately
# ---------------------------------------------------------------------------
def test_hard_assertion_5_block2_recording_in_train_val_raises(tmp_path):
    manifest = dict(SIM_MANIFEST)
    manifest["u9"] = {"spk_anon": "SPK_902", "cohort": "control",
                      "word": "zulu", "mics": "5", "block": "B2"}

    def bad_role_ids(fold, role):
        return ["u1", "u9"] if role == "train" else ["u5"]

    deps = _deps(manifest=manifest, role_ids_fn=bad_role_ids,
                 block2_reserved={("SPK_902", "B2")})
    out = tmp_path / "out"
    code = _run_main(deps, out, tmp_path / "r.json")
    assert code == 4
    fail = json.loads((out / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "TestAccessError"
    assert "Block-2" in fail["error"]


# ---------------------------------------------------------------------------
# (6) finished units are not retrained after a restart
# ---------------------------------------------------------------------------
def test_hard_assertion_6_completed_units_skipped_after_restart(tmp_path):
    deps = _deps()
    out = tmp_path / "out"
    assert _run_main(deps, out, tmp_path / "r1.json") == 0
    models_after_first = deps["_calls"]["model"]
    rep1 = _report(tmp_path / "r1.json")
    assert len(rep1["runs"]) == 14

    assert _run_main(deps, out, tmp_path / "r2.json") == 0
    rep2 = _report(tmp_path / "r2.json")
    assert len(rep2["runs"]) == 0
    assert len(rep2["skipped"]) == 14
    assert deps["_calls"]["model"] == models_after_first   # no new model / no retraining


# ---------------------------------------------------------------------------
# (7) simulated flow completes all 14 dev units (fold_05/08 x V0-V6)
# ---------------------------------------------------------------------------
def test_hard_assertion_7_full_simulated_flow_14_units(tmp_path):
    deps = _deps()
    out_file = tmp_path / "r.json"
    code = _run_main(deps, tmp_path / "out", out_file)
    assert code == 0
    rep = _report(out_file)
    assert rep["status"] == "PASS"
    assert len(rep["runs"]) == 14
    units = {(r["fold_id"], r["variant"]) for r in rep["runs"]}
    assert units == {(f, v) for f in DEV_FOLDS for v in VARIANTS}
    for run in rep["runs"]:
        assert run["loaded_best_step"] == run["best_step"]
        assert run["inference_model"].startswith("best.pt@step")
        assert run["val_ce_loss"] == run["val_ce_loss"]
        assert run["router_collapsed"] in (False, None)
    assert rep["budget"]["used_seconds"] > 0
    done = json.loads((tmp_path / "out" / "d1_done.json").read_text(encoding="utf-8"))
    assert len(done["units"]) == 14


# ---------------------------------------------------------------------------
# helpers: per-variant e2e, resume, real generate, budget abort
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_cpu_e2e_best_pt(tmp_path, variant):
    meta = D1.train_variant(
        variant, model_factory=lambda: _tiny_model(), train_ids=SIM_TRAIN,
        val_ids=SIM_VAL, manifest=SIM_MANIFEST, feats_fn=_feats, labels_fn=_labels,
        decode_fn=_stub_decode, cfg=_cfg(), ckpt_dir=tmp_path / variant, device="cpu")
    assert meta["loaded_best_step"] == meta["best_step"]
    assert meta["val_ce_loss"] == meta["val_ce_loss"]
    assert (tmp_path / variant / "best.pt").exists()
    assert meta["peak_gpu_mem_mb"] is None          # CPU run


def test_resume_after_interruption(tmp_path):
    with pytest.raises(Interrupted):
        D1.train_variant("V4", model_factory=lambda: _tiny_model(),
                         train_ids=SIM_TRAIN, val_ids=SIM_VAL, manifest=SIM_MANIFEST,
                         feats_fn=_feats, labels_fn=_labels, decode_fn=_stub_decode,
                         cfg=_cfg(), ckpt_dir=tmp_path / "v4", device="cpu",
                         interrupt_after_eval=1)
    meta = D1.train_variant("V4", model_factory=lambda: _tiny_model(),
                            train_ids=SIM_TRAIN, val_ids=SIM_VAL, manifest=SIM_MANIFEST,
                            feats_fn=_feats, labels_fn=_labels, decode_fn=_stub_decode,
                            cfg=_cfg(), ckpt_dir=tmp_path / "v4", device="cpu")
    assert meta["loaded_best_step"] == meta["best_step"]


def test_budget_seconds_abort_inside_train_variant(tmp_path):
    with pytest.raises(D1.BudgetExceeded):
        D1.train_variant("V0", model_factory=lambda: _tiny_model(),
                         train_ids=SIM_TRAIN, val_ids=SIM_VAL, manifest=SIM_MANIFEST,
                         feats_fn=_feats, labels_fn=_labels, decode_fn=_stub_decode,
                         cfg=_cfg(), ckpt_dir=tmp_path / "v0", device="cpu",
                         budget_seconds=0.0)


def test_real_generate_on_restored_best(tmp_path):
    models = []

    def factory(_variant=None):
        m = _tiny_model()
        models.append(m)
        return m

    meta = D1.train_variant(
        "V0", model_factory=factory, train_ids=SIM_TRAIN, val_ids=SIM_VAL,
        manifest=SIM_MANIFEST, feats_fn=_feats, labels_fn=_labels,
        decode_fn=_stub_decode, cfg=_cfg(), ckpt_dir=tmp_path / "v0", device="cpu")
    assert meta["loaded_best_step"] == meta["best_step"]
    model = models[0]
    payload = torch.load(tmp_path / "v0" / "best.pt", map_location="cpu",
                         weights_only=False)
    for k, v in model.state_dict().items():
        assert torch.equal(v, payload["model"][k])

    class StubTok:
        @staticmethod
        def batch_decode(seq, skip_special_tokens=True):
            return ["zulu"] * int(seq.shape[0])

    hyps = D1.generate_hypotheses(model, SIM_VAL, _feats, StubTok(), "cpu")
    assert len(hyps) == len(SIM_VAL)
    assert all(isinstance(h, str) and h for h in hyps)

    # real Whisper generate returns token ids in range
    with torch.no_grad():
        seq = model.generate(torch.stack([_feats(u) for u in SIM_VAL[:2]]),
                             max_new_tokens=64, num_beams=1, do_sample=False)
    assert seq.dim() == 2 and int(seq.max()) < model.config.vocab_size


def test_sparse_collapse_rule_uses_load_and_dense_uses_probability():
    # uniform-probability router with a degenerate top-2 tie-break: not a probability collapse
    stats = {"max_expert_load": 1.0, "max_mean_prob": 0.25}
    assert D1.router_is_collapsed("V3", stats, 0.85) is False
    assert D1.router_is_collapsed("V4", stats, 0.85) is False
    # sparse collapse needs BOTH load and probability concentration
    assert D1.router_is_collapsed(
        "V3", {"max_expert_load": 0.95, "max_mean_prob": 0.95}, 0.85) is True
    assert D1.router_is_collapsed(
        "V3", {"max_expert_load": 0.5, "max_mean_prob": 0.95}, 0.85) is False
    # dense: load is always 1.0, so only the probability mass may trigger it
    assert D1.router_is_collapsed(
        "V5", {"max_expert_load": 1.0, "max_mean_prob": 0.25}, 0.85) is False
    assert D1.router_is_collapsed(
        "V5", {"max_expert_load": 1.0, "max_mean_prob": 0.95}, 0.85) is True
    assert D1.router_is_collapsed("V2", stats, 0.85) is None
