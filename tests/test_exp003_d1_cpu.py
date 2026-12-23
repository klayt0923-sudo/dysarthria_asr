"""CPU tests for the EXP003 v0.3.1 D1 entry (tiny Whisper, no audio, no GPU).

Covers the v0.3 hard assertions (updated for the isolated layout) plus the
v0.3.1 negative assertions:
  (1) smoke only allows fold_05, 7 units
  (2) smoke per variant <= 4 optimizer steps (exactly 4, evals at 2 and 4)
  (3) last unit over budget returns exit code 3
  (4) router-collapse failed unit is not written to done
  (5) after smoke the formal D1 still has 14 pending units
  (6) smoke time accurately deducts the shared 162,000 s D1 budget
  (7) Block-2 reserved recording injection still returns exit code 4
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


def _sim_manifest():
    m = {}
    for i in range(8):
        spk = "SPK_901" if i < 4 else "SPK_902"
        m[f"u{i + 1}"] = {"spk_anon": spk, "cohort": "control",
                          "word": "zulu", "mics": "5", "block": "B1"}
    return m


SIM_MANIFEST = _sim_manifest()
SIM_ROLES = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"},
             "fold_08": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}
SIM_TRAIN = ["u1", "u2", "u3", "u4"]
SIM_VAL = ["u5", "u6", "u7", "u8"]


def _smoke_manifest():
    m = {}
    for i in range(64):
        m[f"s{i + 1}"] = {"spk_anon": "SPK_901", "cohort": "control",
                          "word": "zulu", "mics": "5", "block": "B1"}
    for i in range(32):
        m[f"s{65 + i}"] = {"spk_anon": "SPK_902", "cohort": "control",
                           "word": "zulu", "mics": "5", "block": "B1"}
    return m


SMOKE_MANIFEST = _smoke_manifest()
SMOKE_ROLES = {"fold_05": {"SPK_901": "train", "SPK_902": "val", "SPK_903": "test"}}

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


def _smoke_decode(ids):
    return [SMOKE_MANIFEST[u]["word"] for u in ids]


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


def _smoke_deps(**over):
    calls = {"model": 0}

    def model_factory(variant):
        calls["model"] += 1
        return _tiny_model()

    d = {
        "manifest": SMOKE_MANIFEST,
        "fold_roles": SMOKE_ROLES,
        "dev_folds": ["fold_05"],
        "block2_reserved": set(),
        "model_factory": model_factory,
        "feats_fn": _feats,
        "labels_fn": _labels,
        "decode_factory": lambda model: (lambda ids: _smoke_decode(ids)),
        "device": "cpu",
        "expected_base_params": None,
        "model_sha": "simulated",
        "cfg_overrides": {},
        "_calls": calls,
    }
    d.update(over)
    return d


def _run_main(deps, out_dir, out_file=None, mode="d1", budget=None, extra=None):
    argv = ["--mode", mode, "--out-dir", str(out_dir)]
    if out_file is not None:
        argv += ["--out", str(out_file)]
    if budget is not None:
        argv += ["--budget-seconds", str(budget)]
    if extra:
        argv += list(extra)
    return D1.main(argv, deps=deps)


def _report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# config / selection / guards
# ---------------------------------------------------------------------------
def test_config_is_pinned_and_locks_d1_and_smoke():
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
    # Sparse collapse rule in the YAML matches the code (load AND probability)
    assert cfg["d1"]["collapse_rules"]["sparse"] == \
        "max_expert_load >= 0.85 AND max_mean_prob >= 0.85"
    sm = cfg["smoke"]
    assert sm["fold"] == "fold_05" and sm["seed"] == 42
    assert sm["variants"] == VARIANTS
    assert sm["n_train_utterances"] == 64 and sm["n_val_utterances"] == 32
    assert sm["optimizer_steps"] == 4 and sm["eval_steps"] == [2, 4]
    assert sm["interrupt_resume_variant"] == "V4"
    assert sm["hard_budget_seconds"] == 3600 == D1.SMOKE_BUDGET_SECONDS
    assert sm["stop_after_smoke"] is True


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
# v0.3 hard assertions (isolated layout)
# ---------------------------------------------------------------------------
def test_hard_assertion_1_default_budget_162000(tmp_path):
    assert D1.D1_BUDGET_SECONDS == 162000.0
    cfg, _sha = D1.load_pinned_config()
    assert cfg["d1"]["budget_seconds"] == 162000
    ledger = D1.BudgetLedger(tmp_path / "budget.json")
    assert ledger.total_seconds == 162000.0
    assert ledger.remaining() == 162000.0


def test_hard_assertion_2_budget_persists_across_restart(tmp_path):
    path = tmp_path / "d1_budget.json"
    first = D1.BudgetLedger(path, total_seconds=10)
    assert first.remaining() == pytest.approx(10.0)
    first.charge(6.0)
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
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "BudgetExceeded"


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


def test_hard_assertion_4_training_exception_nonzero(tmp_path):
    def boom(_variant):
        raise RuntimeError("simulated training failure")

    deps = _deps(model_factory=boom)
    out = tmp_path / "out"
    code = _run_main(deps, out, tmp_path / "r.json")
    assert code != 0
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["status"] == "FAILED"
    assert fail["error_type"] == "RuntimeError"
    assert "simulated training failure" in fail["error"]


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
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "TestAccessError"
    assert "Block-2" in fail["error"]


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
    assert deps["_calls"]["model"] == models_after_first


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
    done = json.loads((tmp_path / "out" / "d1" / "d1_done.json").read_text(encoding="utf-8"))
    assert len(done["units"]) == 14
    # v0.3.2: every variant keeps its best.pt (no automatic cleanup)
    for fold in DEV_FOLDS:
        for variant in VARIANTS:
            ck = tmp_path / "out" / "d1" / "checkpoints" / f"{fold}_{variant}"
            assert (ck / "best.pt").exists()
            assert (ck / "ckpt.pt").exists()


# ---------------------------------------------------------------------------
# v0.3.1 D1-S0 smoke: 7 units, strict steps, then stop
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def smoke_flow(tmp_path_factory):
    base = tmp_path_factory.mktemp("smoke_flow")
    deps = _smoke_deps()
    code = _run_main(deps, base, base / "smoke_report.json", mode="smoke")
    report = json.loads((base / "smoke_report.json").read_text(encoding="utf-8"))
    return {
        "base": base, "deps": deps, "code": code, "report": report,
        "shared": json.loads((base / "d1_budget.json").read_text(encoding="utf-8")),
        "local": json.loads((base / "smoke" / "d1_s0_budget.json").read_text(encoding="utf-8")),
        "done": json.loads((base / "smoke" / "d1_s0_done.json").read_text(encoding="utf-8")),
    }


def test_negative_1_smoke_only_fold05_seven_units(smoke_flow):
    rep = smoke_flow["report"]
    assert smoke_flow["code"] == 0
    assert rep["mode"] == "smoke" and rep["stage"] == "d1_s0_smoke"
    assert rep["fold"] == "fold_05"
    assert len(rep["runs"]) == 7
    assert [r["variant"] for r in rep["runs"]] == VARIANTS
    assert all(r["fold_id"] == "fold_05" for r in rep["runs"])
    assert rep["stops_after_smoke"] is True
    assert len(smoke_flow["done"]["units"]) == 7


def test_negative_1b_smoke_rejects_other_fold(tmp_path):
    deps = _smoke_deps(dev_folds=["fold_08"])
    code = _run_main(deps, tmp_path / "out", tmp_path / "r.json", mode="smoke")
    assert code == 4
    fail = json.loads((tmp_path / "out" / "smoke" / "d1_s0_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "ProtocolViolation"


def test_negative_2_smoke_at_most_four_steps_per_variant(smoke_flow):
    rep = smoke_flow["report"]
    for run in rep["runs"]:
        assert run["optimizer_steps"] == 4
        assert run["optimizer_steps"] <= 4
        assert run["evaluations"] == 2
        assert run["eval_steps"] == [2, 4]
        assert run["n_train"] == 64 and run["n_val"] == 32
        assert run["loaded_best_step"] == run["best_step"]
    v4 = next(r for r in rep["runs"] if r["variant"] == "V4")
    assert v4["interrupt_resume"]["interrupted"] is True
    assert v4["interrupt_resume"]["resumed"] is True
    assert v4["interrupt_resume"]["interrupted_at_step"] == 2
    assert v4["interrupt_resume"]["resumed_steps"] == 2


def test_negative_5_after_smoke_formal_d1_has_14_pending(smoke_flow):
    base = smoke_flow["base"]
    cfg, _sha = D1.load_pinned_config()
    assert smoke_flow["report"]["pending_formal_units"] == 14
    assert D1.pending_formal_units(base, cfg) == 14
    d1_done = base / "d1" / "d1_done.json"
    assert (not d1_done.exists()) or len(
        json.loads(d1_done.read_text(encoding="utf-8")).get("units", {})) == 0


def test_negative_6_smoke_deducts_shared_budget_exactly(smoke_flow):
    shared = smoke_flow["shared"]
    local = smoke_flow["local"]
    rep = smoke_flow["report"]
    assert shared["total_seconds"] == 144000.0          # v0.3.2 per-shard default budget
    assert local["total_seconds"] == 3600.0
    charged = rep["budget"]["charged_seconds"]
    assert charged > 0
    assert shared["used_seconds"] == pytest.approx(charged, abs=1e-3)
    assert local["used_seconds"] == pytest.approx(charged, abs=1e-3)
    assert shared["remaining_seconds"] == pytest.approx(144000.0 - charged, abs=1e-3)
    assert rep["budget"]["used_seconds"] == pytest.approx(charged, abs=1e-3)


# ---------------------------------------------------------------------------
# v0.3.1 negative tests with a patched trainer / clock (deterministic)
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += float(seconds)


def _fake_meta(variant, collapse=False, cost_clock=None, cost=0.0, ckpt_dir=None):
    if cost_clock is not None:
        cost_clock.advance(cost)
    if ckpt_dir is not None:
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        (Path(ckpt_dir) / "best.pt").write_bytes(b"fake-best")
    return {
        "variant": variant, "best_step": 2, "final_step": 4,
        "loaded_best_step": 2, "ckpt_sha256": "a" * 64, "best_sha256": "b" * 64,
        "inference_model": "best.pt@step2", "best_eval": 0.5,
        "epochs_run": 1, "evaluations": 2, "val_ce_loss": 0.5, "val_ce_tokens": 10,
        "val_patient_macro_wer": 0.5, "val_control_macro_wer": 0.5,
        "router_stats": None, "router_collapsed": collapse, "base_params": 1,
        "peak_gpu_mem_mb": None, "steps_this_run": 4, "elapsed_s": 0.1,
        "steps_per_s": None, "utts_per_s": None, "identity": None,
    }


def test_negative_3_last_unit_over_budget_returns_3(tmp_path, monkeypatch):
    """13 units done, the 14th (last pending) overshoots -> exit 3, not done."""
    clock = FakeClock()
    monkeypatch.setattr(D1, "_now", clock)

    def fake_train(variant, *, ckpt_dir, **kw):
        return _fake_meta(variant, cost_clock=clock, cost=100.0, ckpt_dir=ckpt_dir)

    monkeypatch.setattr(D1, "train_variant", fake_train)

    cfg, cfg_sha = D1.load_pinned_config()
    out = tmp_path / "out"
    paths = D1.stage_paths(out, "d1")
    paths["root"].mkdir(parents=True, exist_ok=True)
    units = {}
    first13 = [(f, v) for f in DEV_FOLDS for v in VARIANTS][:13]
    for f, v in first13:
        uid = f"{f}|{v}"
        units[uid] = {"identity": D1.unit_identity(f, v, cfg_sha, "simulated", 42,
                                                    stage="d1")}
    D1.atomic_write_json(paths["done"], {"units": units})
    D1.BudgetLedger(out / "d1_budget.json", total_seconds=1000.0).charge(950.0)

    deps = _deps(budget_total=1000.0)
    code = _run_main(deps, out, tmp_path / "r.json")
    assert code == 3
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "BudgetExceeded"
    assert fail["unit"] == {"fold_id": "fold_08", "variant": "V6"}
    done = json.loads((out / "d1" / "d1_done.json").read_text(encoding="utf-8"))
    assert len(done["units"]) == 13          # last unit not written
    assert "fold_08|V6" not in done["units"]


def test_negative_4_router_collapse_unit_not_in_done(tmp_path, monkeypatch):
    def fake_train(variant, *, ckpt_dir, **kw):
        if variant == "V3":
            return _fake_meta(variant, collapse=True, ckpt_dir=ckpt_dir)
        return _fake_meta(variant, ckpt_dir=ckpt_dir)

    monkeypatch.setattr(D1, "train_variant", fake_train)
    deps = _smoke_deps()
    out = tmp_path / "out"
    code = _run_main(deps, out, tmp_path / "r.json", mode="smoke")
    assert code == 7
    fail = json.loads((out / "smoke" / "d1_s0_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "RouterCollapseError"
    done = json.loads((out / "smoke" / "d1_s0_done.json").read_text(encoding="utf-8"))
    assert sorted(done["units"]) == ["fold_05|V0", "fold_05|V1", "fold_05|V2"]
    assert "fold_05|V3" not in done["units"]


def test_negative_7_blocked_recording_still_exit_4(tmp_path):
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
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "TestAccessError"
    assert "Block-2" in fail["error"]


# ---------------------------------------------------------------------------
# budget gate / stage checks / helpers
# ---------------------------------------------------------------------------
def test_budget_gate_checks_elapsed_time(tmp_path):
    ledger = D1.BudgetLedger(tmp_path / "b.json", total_seconds=10)
    ledger.charge(6.0)
    fake = {"now": 100.0}
    gate = D1.BudgetGate([ledger], now_fn=lambda: fake["now"])
    gate.check("train")                      # 6 + 0 <= 10
    fake["now"] = 105.0                      # 6 + 5 = 11 > 10
    with pytest.raises(D1.BudgetExceeded):
        gate.check("val")


def test_budget_checked_at_all_stages(tmp_path):
    stages = []
    D1.train_variant(
        "V3", model_factory=lambda: _tiny_model(), train_ids=SIM_TRAIN,
        val_ids=SIM_VAL, manifest=SIM_MANIFEST, feats_fn=_feats, labels_fn=_labels,
        decode_fn=_stub_decode, cfg=_cfg(), ckpt_dir=tmp_path / "v3", device="cpu",
        budget_check=lambda stage: stages.append(stage))
    assert {"train", "val", "generate", "router", "unit_end"} <= set(stages)


def test_smoke_and_d1_directories_are_isolated(smoke_flow):
    base = smoke_flow["base"]
    assert (base / "smoke" / "d1_s0_done.json").exists()
    assert (base / "smoke" / "d1_s0_budget.json").exists()
    assert (base / "smoke" / "stage_identity.json").exists()
    assert not (base / "d1" / "d1_done.json").exists()
    assert (base / "d1_budget.json").exists()          # only the shared ledger
    ident = json.loads((base / "smoke" / "stage_identity.json").read_text(encoding="utf-8"))
    assert ident["stage"] == "smoke"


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
    assert meta["peak_gpu_mem_mb"] is None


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

    with torch.no_grad():
        seq = model.generate(torch.stack([_feats(u) for u in SIM_VAL[:2]]),
                             max_new_tokens=64, num_beams=1, do_sample=False)
    assert seq.dim() == 2 and int(seq.max()) < model.config.vocab_size


def test_sparse_collapse_rule_uses_load_and_dense_uses_probability():
    stats = {"max_expert_load": 1.0, "max_mean_prob": 0.25}
    assert D1.router_is_collapsed("V3", stats, 0.85) is False
    assert D1.router_is_collapsed("V4", stats, 0.85) is False
    assert D1.router_is_collapsed(
        "V3", {"max_expert_load": 0.95, "max_mean_prob": 0.95}, 0.85) is True
    assert D1.router_is_collapsed(
        "V3", {"max_expert_load": 0.5, "max_mean_prob": 0.95}, 0.85) is False
    assert D1.router_is_collapsed(
        "V5", {"max_expert_load": 1.0, "max_mean_prob": 0.25}, 0.85) is False
    assert D1.router_is_collapsed(
        "V5", {"max_expert_load": 1.0, "max_mean_prob": 0.95}, 0.85) is True
    assert D1.router_is_collapsed("V2", stats, 0.85) is None


# ---------------------------------------------------------------------------
# v0.3.2: fp16 + GradScaler, 11h soft session stop, shards/merge, kaggle glue
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_fp16_step0_logits_equal_base(variant):
    from src.models.exp003_adapters import inject_variant

    x = torch.randn(2, 80, 3000, generator=torch.Generator().manual_seed(123)).half()
    ids = torch.tensor([[1], [1]])
    base = _tiny_model().half().eval()
    with torch.no_grad():
        base_logits = base(input_features=x, decoder_input_ids=ids).logits
    var = _tiny_model()
    inject_variant(var, variant)
    var = var.half().eval()
    with torch.no_grad():
        var_logits = var(input_features=x, decoder_input_ids=ids).logits
    assert torch.isfinite(var_logits).all()
    assert float((var_logits.float() - base_logits.float()).abs().max()) == 0.0


def test_fp16_training_and_scaler_checkpoint_restore(tmp_path):
    cfg = _cfg(max_epochs=2)
    ckpt = tmp_path / "v0_fp16"
    with pytest.raises(Interrupted):
        D1.train_variant(
            "V0", model_factory=lambda: _tiny_model(), train_ids=SIM_TRAIN,
            val_ids=SIM_VAL, manifest=SIM_MANIFEST, feats_fn=_feats,
            labels_fn=_labels, decode_fn=_stub_decode, cfg=cfg, ckpt_dir=ckpt,
            device="cpu", interrupt_after_eval=1, precision="fp16")
    st = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    assert st["global_step"] == 1
    meta = D1.train_variant(
        "V0", model_factory=lambda: _tiny_model(), train_ids=SIM_TRAIN,
        val_ids=SIM_VAL, manifest=SIM_MANIFEST, feats_fn=_feats,
        labels_fn=_labels, decode_fn=_stub_decode, cfg=cfg, ckpt_dir=ckpt,
        device="cpu", precision="fp16")
    assert meta["steps_this_run"] == 1
    assert meta["precision"] == "fp16"
    assert meta["scaler_state"]["scale"] > 0
    # scaler was saved after step 1 (tracker 1), restored, then updated at step 2
    assert meta["scaler_state"]["_growth_tracker"] == 2
    assert meta["val_ce_loss"] == meta["val_ce_loss"]


def test_fp16_cli_precision_recorded_and_scaler_state(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}})
    out, r = tmp_path / "out", tmp_path / "r.json"
    code = _run_main(deps, out, r, extra=["--folds", "fold_05", "--precision", "fp16"])
    assert code == 0
    rep = _report(r)
    assert rep["precision"]["requested"] == "fp16"
    assert rep["hardware"]["device_name"]
    assert "torch" in rep["hardware"]
    assert len(rep["runs"]) == 1
    run = rep["runs"][0]
    assert run["precision"] == "fp16"
    assert isinstance(run["scaler_state"], dict)
    assert run["scaler_state"].get("scale", 0) > 0


def test_precision_mixing_in_same_out_dir_rejected(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}})
    out = tmp_path / "out"
    assert _run_main(deps, out, tmp_path / "r1.json",
                     extra=["--folds", "fold_05"]) == 0
    code = _run_main(deps, out, tmp_path / "r2.json",
                     extra=["--folds", "fold_05", "--precision", "fp16"])
    assert code == 4
    fail = json.loads((out / "d1" / "d1_failure.json").read_text(encoding="utf-8"))
    assert fail["error_type"] == "IdentityMismatch"


def test_soft_session_stop_exit_0_and_resume(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}})
    out, r1 = tmp_path / "out", tmp_path / "r1.json"
    code = _run_main(deps, out, r1,
                     extra=["--folds", "fold_05", "--max-session-seconds", "0.000001"])
    assert code == 0
    rep = _report(r1)
    assert rep["status"] == "PARTIAL_SESSION_STOP"
    assert len(rep["runs"]) == 0
    assert not (out / "d1" / "d1_failure.json").exists()
    ckpt = out / "d1" / "checkpoints" / "fold_05_V0"
    assert (ckpt / "ckpt.pt").exists() and (ckpt / "state.json").exists()
    st = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    assert st["global_step"] == 1
    done = json.loads((out / "d1" / "d1_done.json").read_text(encoding="utf-8"))
    assert done["units"] == {}
    # resume from the same out dir: continues from step 1 and finishes the unit
    r2 = tmp_path / "r2.json"
    code2 = _run_main(deps, out, r2, extra=["--folds", "fold_05"])
    assert code2 == 0
    rep2 = _report(r2)
    assert rep2["status"] == "PASS"
    assert len(rep2["runs"]) == 1
    run = rep2["runs"][0]
    assert run["steps_this_run"] == 1 and run["final_step"] == 2
    assert run["loaded_best_step"] == run["best_step"]


def test_soft_session_stop_at_unit_end_exit_0(tmp_path, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(D1, "_now", clock)

    def fake_train(variant, **kw):
        return _fake_meta(variant, cost_clock=clock, cost=150.0, ckpt_dir=kw["ckpt_dir"])

    monkeypatch.setattr(D1, "train_variant", fake_train)
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}},
                 max_session_seconds=100.0)
    out, r = tmp_path / "out", tmp_path / "r.json"
    code = _run_main(deps, out, r, extra=["--folds", "fold_05"])
    assert code == 0
    rep = _report(r)
    assert rep["status"] == "PARTIAL_SESSION_STOP"
    assert len(rep["runs"]) == 1
    assert rep["soft_stop"]["unit"] == {"fold_id": "fold_05", "variant": "V0"}
    done = json.loads((out / "d1" / "d1_done.json").read_text(encoding="utf-8"))
    assert len(done["units"]) == 1


def _merge_module():
    import importlib.util
    path = REPO / "scripts" / "merge_d1_shards.py"
    spec = importlib.util.spec_from_file_location("merge_d1_shards_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SHARD_LAYOUT = (
    ("fold_05", "V0,V1,V2,V6"),
    ("fold_05", "V3,V4,V5"),
    ("fold_08", "V0,V1,V2,V6"),
    ("fold_08", "V3,V4,V5"),
)


def test_variants_subset_cli_filter(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}})
    out, rf = tmp_path / "out", tmp_path / "r.json"
    assert _run_main(deps, out, rf, extra=["--folds", "fold_05",
                                           "--variants", "V0,V6",
                                           "--precision", "fp16"]) == 0
    rep = _report(rf)
    assert rep["variants"] == ["V0", "V6"]
    assert [r["variant"] for r in rep["runs"]] == ["V0", "V6"]
    bad = _run_main(_deps(), tmp_path / "bad", tmp_path / "b.json",
                    extra=["--folds", "fold_05", "--variants", "V9"])
    assert bad == 4


def test_four_shards_and_merge_14_units(tmp_path):
    deps = _deps()
    dirs = []
    for i, (fold, variants) in enumerate(SHARD_LAYOUT):
        out = tmp_path / f"shard_{i}"
        rf = out / "d1_report.json"
        assert _run_main(deps, out, rf, budget=144000,
                         extra=["--folds", fold, "--variants", variants,
                                "--precision", "fp16"]) == 0
        rep = _report(rf)
        assert rep["dev_folds"] == [fold]
        assert rep["variants"] == variants.split(",")
        assert len(rep["runs"]) == len(variants.split(","))
        assert rep["precision"]["requested"] == "fp16"
        assert rep["git_commit"]
        dirs.append(out)
    mod = _merge_module()
    merged = mod.merge([str(d) for d in dirs], out_path=tmp_path / "merged.json")
    assert merged["status"] == "PASS"
    assert merged["unit_count"] == 14
    assert merged["pending_units"] == []
    assert merged["duplicate_units"] == []
    assert merged["errors"] == []
    assert merged["precision"] == "fp16"
    assert merged["git_commit"]
    assert merged["elapsed_seconds_total"] > 0
    assert merged["budget"]["per_shard_cap_seconds"] == 144000.0
    assert merged["budget"]["aggregate_cap_seconds"] == 504000.0
    assert merged["budget"]["used_seconds"] > 0
    assert (tmp_path / "merged.json").exists()

    # duplicate shard must be rejected as INVALID
    dup = mod.merge([str(d) for d in dirs] + [str(dirs[0])])
    assert dup["status"] == "INVALID"
    assert any("duplicate" in e for e in dup["errors"])


def test_merge_incomplete_lists_pending(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}})
    out = tmp_path / "shard_fold_05"
    assert _run_main(deps, out, out / "d1_report.json",
                     extra=["--folds", "fold_05", "--precision", "fp16"]) == 0
    mod = _merge_module()
    merged = mod.merge([str(out)], out_path=tmp_path / "m.json")
    assert merged["status"] == "INCOMPLETE"
    assert merged["unit_count"] == 1
    assert len(merged["pending_units"]) == 13


def test_budget_cap_allows_144000_and_rejects_above(tmp_path):
    deps = _deps(cfg_overrides={"training": {"max_epochs": 2}, "d1": {"variants": ["V0"]}})
    assert _run_main(deps, tmp_path / "ok", tmp_path / "r.json", budget=144000,
                     extra=["--folds", "fold_05"]) == 0
    code = _run_main(deps, tmp_path / "over", tmp_path / "r2.json", budget=144001,
                     extra=["--folds", "fold_05"])
    assert code == 3


def test_kaggle_scaffold_metadata_and_scripts():
    kdir = REPO / "scripts" / "kaggle"
    templates = sorted(kdir.glob("kernel-metadata.*.template.json"))
    assert len(templates) == 2
    for t in templates:
        meta = json.loads(t.read_text(encoding="utf-8"))
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is True
    upload = (kdir / "upload_private_dataset.sh").read_text(encoding="utf-8")
    cmd_lines = [ln for ln in upload.splitlines() if not ln.lstrip().startswith("#")]
    assert not any("--public" in ln or " -u " in ln for ln in cmd_lines)
    assert any("datasets create -p" in ln for ln in cmd_lines)
    assert "KAGGLE_CONFIG_DIR" in upload
    import re
    for f in list(kdir.iterdir()) + [REPO / "scripts" / "merge_d1_shards.py"]:
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="ignore")
            assert not re.search(r"KGAT_[0-9a-fA-F]{32}", text), f.name


def test_kaggle_runner_builds_two_device_commands(tmp_path):
    import importlib.util
    path = REPO / "scripts" / "kaggle" / "kaggle_d1_runner.py"
    spec = importlib.util.spec_from_file_location("kaggle_d1_runner_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.SHARD_SPECS["fold_05"] == (("f05_s0", "0", "V0,V1,V2,V6"),
                                          ("f05_s1", "1", "V3,V4,V5"))
    assert mod.SHARD_SPECS["fold_08"] == (("f08_s0", "0", "V0,V1,V2,V6"),
                                          ("f08_s1", "1", "V3,V4,V5"))
    cmd0, env0 = mod.build_shard_command(
        "fold_05", "0", shard_name="f05_s0", out_dir=tmp_path / "a",
        model_dir="/m", audio_root="/a", variants="V0,V1,V2,V6")
    assert env0["CUDA_VISIBLE_DEVICES"] == "0"
    assert "fold_05" in cmd0 and "V0,V1,V2,V6" in cmd0 and "fp16" in cmd0
    assert "--variants" in cmd0 and "--max-session-seconds" in cmd0
    assert "144000.0" in cmd0
    cmd1, env1 = mod.build_shard_command(
        "fold_08", "1", shard_name="f08_s1", out_dir=tmp_path / "b",
        model_dir="/m", audio_root="/a", variants="V3,V4,V5")
    assert env1["CUDA_VISIBLE_DEVICES"] == "1"
    assert "fold_08" in cmd1 and "V3,V4,V5" in cmd1


def test_kaggle_runner_verifies_sha_and_extracts(tmp_path):
    import importlib.util
    import tarfile
    path = REPO / "scripts" / "kaggle" / "kaggle_d1_runner.py"
    spec = importlib.util.spec_from_file_location("kaggle_d1_runner_t2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    inp = tmp_path / "input"
    inp.mkdir()
    (inp / "audio").mkdir()
    (inp / "audio" / "SPK_001").mkdir()
    (inp / "audio" / "SPK_001" / "x_M5.wav").write_bytes(b"RIFF")
    (inp / "model").mkdir()
    (inp / "model" / "whisper-small.en").mkdir()
    (inp / "model" / "whisper-small.en" / "config.json").write_text("{}")
    audio_tar = inp / "uaspeech_m5.tar.bin"
    model_tar = inp / "whisper_small_en.tar.bin"
    with tarfile.open(audio_tar, "w") as tf:
        tf.add(str(inp / "audio" / "SPK_001" / "x_M5.wav"), arcname="audio/SPK_001/x_M5.wav")
    with tarfile.open(model_tar, "w") as tf:
        tf.add(str(inp / "model" / "whisper-small.en" / "config.json"),
               arcname="whisper-small.en/config.json")
    (inp / "anon_salt.txt").write_text("salty")
    import hashlib
    bundle = {"schema_version": "1.0", "dataset": "dsr-uaspeech-m5-private",
              "n_audio_files": 1, "n_model_files": 1,
              "tar_bin": {
                  "uaspeech_m5.tar.bin": {"sha256": hashlib.sha256(audio_tar.read_bytes()).hexdigest()},
                  "whisper_small_en.tar.bin": {"sha256": hashlib.sha256(model_tar.read_bytes()).hexdigest()},
              }}
    (inp / "bundle_manifest.json").write_text(json.dumps(bundle))
    tmp_root = tmp_path / "tmp"
    info = mod.verify_and_extract(str(inp), str(tmp_root))
    assert (tmp_root / "audio" / "SPK_001" / "x_M5.wav").exists()
    assert (tmp_root / "whisper-small.en" / "config.json").exists()
    assert info["salt_file"] is not None
    # tampering with the archive must fail the sha256 check
    audio_tar.write_bytes(audio_tar.read_bytes() + b"tamper")
    with pytest.raises(RuntimeError):
        mod.verify_and_extract(str(inp), str(tmp_path / "tmp2"))
