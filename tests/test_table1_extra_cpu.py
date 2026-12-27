"""Only synthetic waveforms, tiny Whisper, and the public anonymous split counts."""
import csv
import gzip
import json
import math
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
from src.train import run_table1_extra as X
from src.models.exp003_v2_adapters import inject_v2


def test_original_fold_counts_and_shuffle():
    cfg = X.L.parse_config(X.L.load_pinned_config()[0])
    assert X.file_sha256(X.FOLDS) == X.FOLD_SHA
    assert X.L.lr_scale(0, 10980, .1) == 1/1098
    assert X.D.V2.lr_scale(0, 10980, .1) == 0
    manifest = {}
    index = {}
    with X.FOLDS.open() as fh:
        for row in csv.DictReader(fh):
            if row["fold_id"] != "fold_00":
                continue
            spk = row["spk_anon"]
            for i in range(int(row["n_utterances_eval_mic5"])):
                uid = f"{spk}_{i}"
                manifest[uid] = dict(spk_anon=spk, cohort=row["cohort"], block="B1", prompt_id=str(i))
                index[X.audio_key(manifest[uid])] = uid
    assert len(manifest) == 21381
    seen = set()
    for i in range(15):
        f = f"fold_{i:02d}"
        tr, va, te = X.plan_fold(f, manifest, index, cfg)
        assert not seen.intersection(te)
        seen.update(te)
        r = random.Random(42+i)
        inputs = [tr, [u for u in tr if manifest[u]["cohort"] == "control"], va, te]
        expected = []
        for batch in inputs:
            b = sorted(batch)
            r.shuffle(b)
            expected.append(b)
        random.Random(42).shuffle(expected[0])
        assert (tr, va, te) == (expected[0], expected[2], expected[3])
        p = X.L.plan_steps(len(tr), cfg)
        assert p["steps_per_epoch"] == math.ceil(len(tr)/16)
        assert p["steps_per_eval"] in {549,550}
    assert len(seen)==11436


def test_d1_gate_batch_provider_1based():
    ids = list(range(11695))
    for epoch in range(3):
        batches = [X.D.train_batch_ids(ids, 42, 1+epoch*731+i, 731) for i in range(731)]
        assert [len(g) for g in X.L.accum_micro_batches(batches[-1],4)] == [4,4,4,3]
        assert sorted(u for b in batches for u in b) == ids
        assert batches[0] == X.D.epoch_order(ids, 42, epoch)[:16]


def test_no_extra_epoch_after_patience(tmp_path):
    m = torch.nn.Linear(1,1)
    def make():
        opt = torch.optim.AdamW(m.parameters())
        return X.Engine(m,opt,torch.optim.lr_scheduler.LambdaLR(opt,lambda s:1.),
                        dict(steps_per_eval=1, per_device_batch_size=1,
                             steps_per_epoch=2, max_epochs=10, early_stopping_patience=4))
    e = make()
    e.state.best_step = e.state.global_step = 1
    e.save(tmp_path, True)
    e.state.global_step = 5
    e.state.patience = 4
    e.save(tmp_path, False)
    r = X.restore_or_train(make(), [1,2], None, None, tmp_path)
    assert r["final_step"] == 5 and r["loaded_best_step"] == 1


class Tok:
    all_special_ids = [60,61,62,63]
    eos_token_id = 60
    eot_token_id = 60

    def __call__(self, text, **kw):
        return SimpleNamespace(input_ids=[5, 6])

    def decode(self, ids, **kw):
        return "zulu"

    def batch_decode(self, ids, **kw):
        return ["zulu"] * len(ids)


def tiny_model(path, variant, seed, device):
    cfg = WhisperConfig(vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=4, decoder_attention_heads=4,
                        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
                        max_source_positions=20, max_target_positions=128,
                        decoder_start_token_id=61, eos_token_id=60, pad_token_id=60,
                        bos_token_id=60, suppress_tokens=None, begin_suppress_tokens=None)
    m = WhisperForConditionalGeneration(cfg)
    if variant == "V1":
        inject_v2(m, variant)
    else:
        X.WB.inject_wallbreaker(m, variant)
    return m.to(device)


@pytest.mark.parametrize("variant", ["V1", "W1", "W2", "W3", "W2_core"])
def test_cpu_unit_with_best_resume_and_optional_gate(tmp_path, monkeypatch, variant):
    cfg = X.L.parse_config()
    cfg.raw.update(model_dir="synthetic", max_epochs=2, _words=["zulu"])
    monkeypatch.setattr(X.D, "build_unit_model", tiny_model)
    tm = tiny_model("",variant,42,"cpu")
    monkeypatch.setitem(X.EXPECTED,variant,sum(p.numel() for p in tm.parameters() if p.requires_grad))
    def features(x, **kw):
        return SimpleNamespace(input_features=torch.ones(1,80,40)*float(x[0]))
    proc = SimpleNamespace(tokenizer=Tok(),feature_extractor=features)
    manifest, paths = {}, {}
    for i in range(1, 9):
        s = f"SPK_{i:03d}"
        u = s+"_B1_CW1"
        manifest[u] = dict(spk_anon=s, block="B1", prompt_id="CW1", word="zulu",
                          severity_band="control" if i==6 else "mild",
                          cohort="control" if i==6 else "dysarthric",prompt_kind="common_word")
        paths[u] = tmp_path/(u+".wav")
        X.sf.write(paths[u], np.full(1000+i, .01*i), 16000)
    k = list(manifest)
    ck = tmp_path/"ckpt"
    args = ("fold_05", "V1" if variant=="V1" else "Ours", variant, (k[:5], k[5:7], k[7:]),
            manifest, paths, proc, ["zulu"], cfg, ck, variant!="V1")
    rows, meta = X.run_unit(*args, device="cpu")
    assert meta["loaded_best_step"] == meta["best_step"] > 0
    assert rows[0]["utt_id"] == k[-1]
    schema = tmp_path/"schema.json"
    schema.write_text(json.dumps(X.extended_schema()))
    X.RC._validate_row(X.RC._load_validator(schema), rows[0])
    r2, meta2 = X.run_unit(*args, device="cpu")
    assert r2 == rows and meta == meta2
    assert meta["trainable"] == meta["stage1_trainable"] + meta["gate_trainable"]
    if variant in ("W2", "W2_core"):
        for file, suffix in (("best.pt", ".pissa_res_sha256"), ("ckpt.pt", ".base_layer.weight")):
            p = ck / file
            original = p.read_bytes()
            saved = torch.load(p, map_location="cpu", weights_only=False)
            key = next(k for k in saved["model"] if k.endswith(suffix))
            saved["model"][key].view(-1)[0] += 1
            torch.save(saved, p)
            with pytest.raises(RuntimeError, match="PiSSA residual mismatch"):
                X.run_unit(*args, device="cpu")
            p.write_bytes(original)


def test_recompute_six_systems_and_key_mismatch(tmp_path):
    folds = tmp_path/"folds.csv"
    manifest = tmp_path/"manifest.csv.gz"
    vocab = tmp_path/"vocab.csv.gz"
    schema = tmp_path/"schema.json"
    schema.write_text(json.dumps(X.extended_schema()))
    old = tmp_path/"old.jsonl.gz"
    new = tmp_path/"new.jsonl.gz"
    cfg = X.L.parse_config()
    cfg.raw["_words"] = ["zulu"]
    with gzip.open(vocab,"wt") as file:
        file.write("word\nzulu\n")
    records, plans, preds = {}, {}, []
    with folds.open("w") as fold, gzip.open(manifest,"wt") as man:
        fold.write("fold_id,spk_anon,role\n")
        man.write("utt_id,spk_anon,mics\n")
        for i in range(15):
            f, s = f"fold_{i:02d}", f"SPK_{i+1:03d}"
            u = s+"_B1_CW1"
            fold.write(f"{f},{s},test\n")
            man.write(f"{u},{s},5\n")
            records[u] = dict(spk_anon=s, block="B1", prompt_id="CW1", word="zulu",
                              severity_band="mild",cohort="dysarthric",prompt_kind="common_word")
            plans[f] = ([],[],[u])
            for sys in X.OLD+X.NEW:
                preds.extend(X.rows_for(sys, f, [u], records, ["zulu"], ["zulu"], cfg))
    for path, systems in ((old,X.OLD),(new,X.NEW)):
        X.L.append_predictions_atomic(path,[r for r in preds if r["system"] in systems])
        X.check_archive(path,systems,plans,records)
    r = X.RC.recompute_full([old, new], folds, manifest, vocab, systems=X.OLD+X.NEW,
                            verify_lexicon_fingerprint=False, schema_path=schema, expect_seed=42,expect_total=90)
    assert r["status"] == "PASS"
    plans["fold_00"] = ([],[],["SPK_001_B1_CW2"])
    with pytest.raises((KeyError, RuntimeError)):
        X.check_archive(new, X.NEW, plans, records)


def test_cli_two_arms_idempotent_and_isolated(tmp_path, monkeypatch):
    # Only the orchestration uses fakes here. test_cpu_unit exercises the actual models.
    cfg = X.L.parse_config()
    cfg.raw["_words"] = ["zulu"]
    records, plans, old_rows, ran = {}, {}, [], []
    for i in range(15):
        f, s = f"fold_{i:02d}", f"SPK_{i+1:03d}"
        u = s+"_B1_CW1"
        records[u] = dict(spk_anon=s, block="B1", prompt_id="CW1", word="zulu",
                          severity_band="mild",cohort="dysarthric",prompt_kind="common_word")
        plans[f] = ([],[],[u])
        for arm in X.OLD:
            old_rows.extend(X.rows_for(arm, f, [u], records, ["zulu"], ["zulu"], cfg))
    old = tmp_path/"old.jsonl.gz"
    X.L.append_predictions_atomic(old,old_rows)
    before = X.file_sha256(old)
    out = tmp_path/"trial"
    monkeypatch.setattr(X, "inputs", lambda a,c: (records, {}, plans, ["zulu"], "synthetic"))
    monkeypatch.setattr(X.WhisperProcessor, "from_pretrained", lambda *args,**kw: SimpleNamespace(tokenizer=Tok()))
    monkeypatch.setattr(X.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(X.torch.cuda, "is_bf16_supported", lambda: True)
    def fake_run(f,sys,variant,ids,man,paths,proc,words,c,ck,use_gate):
        ran.append((f,sys,variant))
        ck.mkdir(parents=True,exist_ok=True)
        (ck/"best.pt").write_bytes(b"synthetic")
        return X.rows_for(sys,f,ids[2],man,["zulu"],["zulu"],c),dict(
            best_sha256=X.file_sha256(ck/"best.pt"),gated=False)
    def recompute(paths,folds,manifest,vocab,**kw):
        assert paths == [old,out/"extra_seed42.jsonl.gz"] and kw["expect_total"] == 68616
        assert kw["systems"] == X.OLD+X.NEW
        return {"status":"PASS","n_rows":90}
    monkeypatch.setattr(X, "run_unit",fake_run)
    monkeypatch.setattr(X.RC, "recompute_full",recompute)
    args = ["--model-dir",str(tmp_path),"--audio-root",str(tmp_path),"--old-preds",str(old),
            "--out-dir",str(out),"--manifest",str(old),"--vocab",str(old),"--ours","W1"]
    assert X.main(args+["--check-only"]) == 0 and not out.exists()
    assert X.main(args) == X.main(args) == 0
    assert len(ran) == len(set(ran)) == 30
    assert all(v == ("W1" if sys=="Ours" else "V1") for f,sys,v in ran)
    assert before == X.file_sha256(old)
    assert len(list(X.RC._read_jsonl(out/"extra_seed42.jsonl.gz"))) == 30
    assert len(json.loads((out/"state.json").read_text())["completed"]) == 30
