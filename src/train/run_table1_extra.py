"""Two extra Table-1 systems for the historical EXP001 full-block LOSO.

Run as python -m src.train.run_table1_extra. No edits to either historical runner.
One writer per new output directory. Never read historical hypotheses for training.
"""
import argparse
from collections import Counter
import csv
try:
    import fcntl
except ImportError:  # Windows CPU unit tests: best-effort no-op lock
    class _Fcntl:
        LOCK_EX = 0
        LOCK_NB = 0
        @staticmethod
        def flock(fd, op):
            return None
    fcntl = _Fcntl()
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import random

try:
    import soundfile as sf
except ImportError:  # Windows CPU unit tests
    import wave as _wave
    import numpy as _np

    class _SF:
        @staticmethod
        def write(path, data, sr):
            x = _np.clip(_np.asarray(data) * 32767.0, -32768, 32767).astype("<i2")
            with _wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(x.tobytes())

        @staticmethod
        def read(path, dtype="float32"):
            with _wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            x = _np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
            return x, sr

    sf = _SF()
import torch
from transformers import WhisperProcessor, LogitsProcessorList
import transformers

from src.audits import common, audio_coverage
from src.eval import dsr_metrics as M, recompute_full_loso as RC
from src.eval.recompute import load_lexicon_words
from src.exp import gate_b_smoke as GB
from src.models import exp003_eos_gate as EG, exp003_wallbreakers as WB
from src.train import run_loso_exp001 as L, run_exp003_v2_d1 as D, fit_stopgate as SG
from src.train.engine import Engine, file_sha256

EXP = L.REPO / "experiments/exp_001_baseline"
DATA = L.REPO / "experiments/exp_000_data_audit"
FOLDS = EXP / "loso_15fold.csv"
FOLD_SHA = "d2434135bdbd6ffc5074e9d88edc072fe8eea48fc487263d57d1ca985ddf184b"
EXPECTED = {"V1": 3244032, "W1": 4279680, "W2": 4482432, "W3": 4441104,
            "W2_core": 3446784, "W2_no_dora": 4279680, "W2_no_pissa": 4482432,
            "W2_no_proj": 3640320, "W2_no_conv_ln": 4288896}
NEW = ("V1", "Ours")
OLD = ("B0", "B1", "B2", "B3")


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def extended_schema():
    schema = json.loads((EXP / "predictions_schema.json").read_text(encoding="utf8"))
    schema["properties"]["system"]["enum"] = list(OLD + NEW)
    return schema


def plan_fold(f, manifest, index, cfg, folds=FOLDS):
    roles = GB.load_fold(folds, f)["role"]
    sets = [{s for s, role in roles.items() if role == k} for k in ("train", "val", "test")]
    train, val, test = sets
    cohort = {r["spk_anon"]: r["cohort"] for r in manifest.values()}
    require([len(x) for x in sets] == [23, 4, 1] and set(roles) == set(cohort), f+" split")
    ctl = {s for s in train if cohort[s] == "control"}
    require(len(ctl) == 11 and sum(cohort[s] == "control" for s in val) == 2 and
            all(cohort[s] == "dysarthric" for s in test), f+" cohort")
    rng = random.Random(cfg.raw["seed"] + int(f.split("_")[1]))
    # Keep this otherwise unused train_ctl draw. It advances the original RNG.
    order, _, va, te = [GB.pick(manifest, index, ss, rng, 10**9, k)
                        for ss, k in zip((train, ctl, val, test), ("train","train_ctl","val","test"))]
    random.Random(cfg.raw["seed"]).shuffle(order)
    require(len(order)+len(va)+len(te) == len(manifest), f+" missing M5 audio")
    return order, va, te


def audio_key(row):
    return row["spk_anon"], row["block"], row["prompt_id"]


def inputs(a, cfg):
    require(file_sha256(FOLDS) == FOLD_SHA, "wrong split")
    require(file_sha256(a.model_dir/"model.safetensors") == D.BASE_MODEL_SHA, "wrong base")
    for root in a.audio_root:
        require(root.is_dir(), "audio root missing")
    manifest = {u:r for u,r in D.PKG.load_manifest(a.manifest).items() if "5" in r["mics"].split()}
    require(len(manifest)==21381 and len({audio_key(r) for r in manifest.values()})==21381, "M5 size")
    counts = Counter(r["spk_anon"] for r in manifest.values())
    with FOLDS.open(encoding="utf8") as h:
        for row in csv.DictReader(h):
            require(counts[row["spk_anon"]] == int(row["n_utterances_eval_mic5"]), "M5 per speaker")
    speakers = {p.name.upper() for root in a.audio_root for p in root.iterdir() if p.is_dir()}
    anon = common.build_speaker_map(speakers, common.load_salt(create=False))
    require(set(anon.values()) == set(counts), "speaker map or audio roots")
    for real, spk in anon.items():
        require(all(r["cohort"] == common.cohort_of(real) for r in manifest.values()
                    if r["spk_anon"] == spk), "speaker map cohort mismatch")
    # Use the repository's duplicate-key SHA check before GB collapses keys into a dict.
    digests, _ = audio_coverage.build_index(a.audio_root)
    audio_id = hashlib.sha256(json.dumps(sorted(digests.items())).encode()).hexdigest()
    index = GB.build_audio_index(a.audio_root, anon)
    paths = {u:index[audio_key(r)] for u,r in manifest.items()}
    require(len(set(paths.values())) == len(paths), "non-unique M5 path")
    plans = {f:plan_fold(f, manifest, index, cfg) for f in sorted(RC.load_fold_roles(FOLDS))}
    require(len(plans)==15 and sum(len(t) for _,_,t in plans.values())==11436, "test size")
    words = load_lexicon_words(a.vocab)
    M.verify_lexicon(cfg.raw["lexicon_id"], words)
    return manifest, paths, plans, words, audio_id


def check_archive(path, systems, plans, manifest):
    # Only identity and reference fields, no hypothesis dependency.
    need = {(s, f, u) for f, (_, _, ids) in plans.items() for s in systems for u in ids}
    for r in RC._read_jsonl(path):
        u = r["utt_id"]
        need.remove((r["system"], r["fold_id"], u))
        require(r["seed"] == 42 and r["protocol_id"] == L.PROTOCOL_ID and r["mic"] == 5
                and r["normalizer"] == M.NORMALIZER_VERSION and r["decoder_id"] == "greedy_open_v1"
                and r["lexicon_id"] == "uaspeech_full_449" and audio_key(r) == audio_key(manifest[u])
                and r["ref_norm"] == M.dsr_normalize(manifest[u]["word"]), "archive identity mismatch")
    require(not need, f"archive missing {len(need)} predictions")


def make_optimizer(m, variant, cfg):
    train = [p for p in m.parameters() if p.requires_grad]
    require(sum(p.numel() for p in train)==EXPECTED[variant], "trainable parameter count")
    w = m.model.decoder.embed_tokens.weight
    require(w is m.proj_out.weight and not w.requires_grad, "frozen tie broken")
    kw = dict(lr=cfg.raw["lr_lora"], betas=tuple(cfg.raw["betas"]), weight_decay=cfg.raw["weight_decay"])
    if variant == "V1":
        opt = torch.optim.AdamW(train, **kw)
    else:
        opt = WB.make_optimizer(m, variant, ln_lr=1e-5, ln_weight_decay=0., **kw)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    require(len(ids) == len(set(ids)) and set(ids)==set(map(id, train)), "optimizer coverage")
    return opt, train


def _check_full_pissa(model, sd, prefix, *_):
    # EXP001 restores the full residual, unlike D1's adapter-only checkpoint.
    # Validate saved bytes before load_state_dict can overwrite both tensors.
    for name, layer in model.named_modules():
        if not isinstance(layer, (WB.PiSSADoRALinear, WB.PiSSALinear)):
            continue
        key = prefix + (name + "." if name else "")
        w = sd[key + "base_layer.weight"]
        tag = sd[key + "pissa_res_sha256"]
        require(w.dtype == torch.float32 and tag.dtype == torch.uint8 and tag.shape == (32,)
                and hashlib.sha256(w.detach().cpu().contiguous().numpy().tobytes()).digest()
                == tag.cpu().numpy().tobytes(), f"PiSSA residual mismatch: {name}")


def restore_or_train(engine, order, train, val, ck):
    hook = engine.model.register_load_state_dict_pre_hook(_check_full_pissa)
    try:
        return _restore_or_train(engine, order, train, val, ck)
    finally:
        hook.remove()


def _restore_or_train(engine, order, train, val, ck):
    engine.load(ck)
    if engine.state.patience >= engine.patience_limit:
        # A crash between early stopping and inference must not buy another evaluation.
        restore = engine.load_best(ck)
    else:
        restore = engine.run(order, train, val, ckpt_dir=ck)["restore"]
    require(restore and restore["loaded_best_step"] == engine.state.best_step > 0, "no verified best")
    return restore


def run_unit(fold, system, variant, ids, manifest, paths, proc, words, cfg, ck, use_gate, device="cuda"):
    order, val, test = ids
    tok = proc.tokenizer
    eot = getattr(tok, "eot_token_id", None) or tok.convert_tokens_to_ids("<|endoftext|>")
    allowed = GB.make_allowed_fn(GB.build_trie(tok, words), eot)
    D.init_rng(42)
    m = D.build_unit_model(cfg.raw["model_dir"], variant, seed=42, device=device)
    opt, params = make_optimizer(m, variant, cfg)
    plan = L.plan_steps(len(order), cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s:L.lr_scale(s, plan["total_steps"], cfg.raw["warmup_fraction"]))
    engine = Engine(m, opt, sched, dict(seed=42, per_device_batch_size=cfg.effective_batch,
        steps_per_epoch=plan["steps_per_epoch"], steps_per_eval=plan["steps_per_eval"],
        max_epochs=cfg.raw["max_epochs"], early_stopping_patience=4), device=device)
    gate = None

    @lru_cache(maxsize=L.FEATURE_CACHE_ENTRIES)
    def load(u):
        x, sr = sf.read(str(paths[u]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        require(sr == 16000 and len(x) > 0, "unexpected WAV length or sample rate")
        # Whisper single-segment input: feature extractor truncates to one 30 s window.
        return (proc.feature_extractor(x, sampling_rate=sr, return_tensors="pt").input_features[0],
                min(len(x), 480000))

    def feats(u):
        return load(u)[0]

    def lab(u):
        return L.build_labels(tok, manifest[u]["word"] or "", eot)

    def labels(batch):
        return D.V2._pad_labels([lab(u) for u in batch]).to(device)

    @torch.no_grad()
    def infer(batch, closed=False):
        m.eval()
        out = []
        for i in range(0, len(batch), 8):
            sub = batch[i:i+8]
            x = torch.stack([feats(u) for u in sub]).to(device)
            kw = dict(max_new_tokens=64, num_beams=1, do_sample=False)
            if closed:
                kw["prefix_allowed_tokens_fn"] = allowed
            if gate is None:
                seq = m.generate(x, **kw)
            else:
                counts = [load(u)[1] for u in sub]
                with EG.tap(m, counts) as tap:
                    ctrl = EG._Processor(tap, gate, EG._check(m, gate, x))
                    seq = m.generate(x, use_cache=True, logits_processor=LogitsProcessorList([ctrl]), **kw)
                    require(tap.reads and tap.calls["q"] == tap.reads, "missing gate call")
            texts = tok.batch_decode(seq, skip_special_tokens=True)
            require(len(texts) == len(sub), "prediction count")
            out.extend(s.strip() for s in texts)
        return out

    def control_wer(batch):
        # L.evaluate_validation calls this per control speaker.
        pairs = [M.wer_counts(M.dsr_normalize(manifest[u]["word"]), M.dsr_normalize(h))
                 for u,h in zip(batch, infer(batch), strict=True)]
        return sum(e for e,n in pairs) / sum(n for e,n in pairs)

    controls = {manifest[u]["spk_anon"] for u in val if manifest[u]["cohort"] == "control"}

    def evaluate(_):
        ev = L.evaluate_validation(m, val, manifest, controls, feats, labels, device, control_wer)
        require(math.isfinite(ev["loss"]), "nonfinite val CE")
        print(f"[val] {fold} {variant} step={engine.state.global_step} ce={ev['loss']:.9g}", flush=True)
        return ev

    def train(batch):
        m.train()
        opt.zero_grad(set_to_none=True)
        parts = L.accum_micro_batches(batch, cfg.raw["grad_accum"])
        total = 0.
        for sub in parts:
            # Feature extraction stays fp32 even in a CPU bf16 smoke run.
            x = torch.stack([feats(u) for u in sub]).to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                loss = m(input_features=x, labels=labels(sub)).loss
            (loss/len(parts)).backward()
            total += float(loss.detach()) / len(parts)
        torch.nn.utils.clip_grad_norm_(params, cfg.raw["max_grad_norm"], error_if_nonfinite=True)
        if engine.state.global_step % 100 == 0:
            print(f"[train] {fold} {variant} step={engine.state.global_step+1} loss={total:.6f}", flush=True)
        return total

    restore = restore_or_train(engine, order, train, evaluate, ck)
    if use_gate:
        def provider(step):
            start = ((step-1) % plan["steps_per_epoch"]) * 16
            return [dict(utt_id=u, features=feats(u), labels=lab(u), sample_count=load(u)[1])
                    for u in order[start:start+16]]
        gate = SG.fit(m, tok, order, provider, ck/"stopgate.pt",
                      best_sha256=restore["best_sha256"], fold=fold, order_policy="EXP001-fixed")
        restore["gate_sha256"] = file_sha256(ck/"stopgate.pt")
    n_gate = sum(p.numel() for p in gate.parameters()) if use_gate else 0
    restore.update(variant=variant, gated=use_gate, early_stopping_patience=4,
                   val_ce=engine.state.best_val_loss, plan=plan, stage1_trainable=EXPECTED[variant],
                   gate_trainable=n_gate, trainable=EXPECTED[variant] + n_gate)
    hyp_open, hyp_closed = infer(test), infer(test, True)
    return rows_for(system, fold, test, manifest, hyp_open, hyp_closed, cfg), restore


def rows_for(system, fold_id, test_ids, manifest, hyp_open, hyp_closed, cfg):
    rows = []
    lex = {M.dsr_normalize(w) for w in cfg.raw["_words"]}
    for u, ho, hc in zip(test_ids, hyp_open, hyp_closed, strict=True):
        rec = manifest[u]
        rn = M.dsr_normalize(rec["word"] or "")
        hn, hcn = M.dsr_normalize(ho), M.dsr_normalize(hc)
        ec, nc = M.cer_counts(rn, hn)
        ew, nw = M.wer_counts(rn, hn)
        if not hcn or hcn not in lex or rn not in lex:
            raise ValueError(f"closed decode escaped the lexicon: {hcn!r}")
        rows.append({
            "experiment_id": "EXP003", "protocol_id": L.PROTOCOL_ID, "system": system,
            "model_id": "openai/whisper-small.en", "decoder_id": "greedy_open_v1",
            "decoder_id_closed": "prefix_tree_closed_v1",
            "lexicon_id": cfg.raw["lexicon_id"], "normalizer": M.NORMALIZER_VERSION,
            "seed": int(cfg.raw["seed"]), "fold_id": fold_id, "utt_id": u,
            "spk_anon": rec["spk_anon"], "cohort": rec["cohort"],
            "severity_band": rec["severity_band"], "block": rec["block"],
            "prompt_id": rec["prompt_id"], "prompt_kind": rec["prompt_kind"],
            "word_length_chars": max(1, len(rn)), "mic": 5,
            "ref_text": (rec["word"] or "").strip(), "hyp_text": ho,
            "hyp_text_closed": hc, "ref_norm": rn, "hyp_norm": hn,
            "hyp_closed_norm": hcn, "n_ref_chars": nc, "n_ref_words": nw,
            "edits_char": ec, "edits_word": ew,
            "closed_exact_match": bool(hcn == rn),
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--old-preds", type=Path, required=True, help="Read-only original four-system archive")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ours", choices=WB.WALLBREAKER_VARIANTS, required=True)
    ap.add_argument("--stopgate", action="store_true", help="Only if the final method includes stage 2")
    ap.add_argument("--audio-root", type=Path, action="append", required=True)
    ap.add_argument("--manifest", type=Path, default=DATA/"dsr_manifest.csv.gz")
    ap.add_argument("--vocab", type=Path, default=DATA/"dsr_vocab_freq.csv.gz")
    ap.add_argument("--check-only", action="store_true", help="CPU checks without training or creating a run")
    a = ap.parse_args(argv)
    raw, digest = L.load_pinned_config()
    cfg = L.parse_config(raw)
    require(cfg.raw["seed"] == 42 and cfg.effective_batch == 16, "wrong config")
    if a.ours == "W2":
        require(file_sha256(L.REPO/"src/models/exp003_v2_adapters.py") ==
                "93ab881920b8a5663c4895450541dd2aa86ec3bec1cfb138d041bda7ae44963c",
                "install the complete W2/W3 patch including the residual fingerprint check")
    if a.ours in ("W2", "W3", "W2_core"):
        require(hashlib.sha256(Path(WB.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                == "b9eac967a1fa48f467c29015eab6d28b5fc3d1211261711feb8623aed40c138c",
                "use the W2/W3 patch on 5b014a2 (including W2 ablation variants)")
    manifest, paths, plans, words, audio_id = inputs(a, cfg)
    check_archive(a.old_preds, OLD, plans, manifest)
    cfg.raw.update(model_dir=str(a.model_dir), systems=list(NEW), _words=words)
    proc = WhisperProcessor.from_pretrained(str(a.model_dir), local_files_only=True)
    if a.stopgate:
        tok = proc.tokenizer
        lex = EG.lexical_ids(tok, 51864)
        for word in set(words):
            lab = L.build_labels(tok, word, tok.eos_token_id)
            require(len(lab)>1 and all(0 <= i < tok.eos_token_id for i in lab[:-1])
                    and lex[lab[:-1]].any(), "invalid lexical training token sequence")
    dest = a.out_dir.resolve()
    require(not a.old_preds.resolve().is_relative_to(dest), "use a new output directory")
    print(f"[checked] 15 folds, 11436 test IDs per system; V1 + {a.ours}; gate={a.stopgate}", flush=True)
    if a.check_only:
        return 0

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires bf16 CUDA")
    dest.mkdir(parents=True, exist_ok=True)
    pred = dest/"extra_seed42.jsonl.gz"
    state_path = dest/"state.json"
    schema = dest/"predictions_extra_schema.json"
    identity = dict(ours=a.ours, stopgate=a.stopgate, delta=0, seed=42, config=digest, folds=FOLD_SHA,
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    base=D.BASE_MODEL_SHA, audio=audio_id, code=D.code_digest(), manifest=file_sha256(a.manifest),
                    old=file_sha256(a.old_preds), vocab=file_sha256(a.vocab),
                    runtime={str(f.relative_to(L.REPO)):file_sha256(f) for f in
                             (Path(__file__), Path(L.__file__), Path(SG.__file__), Path(EG.__file__),
                              Path(GB.__file__), Path(M.__file__), L.REPO/"src/train/engine.py",
                              L.REPO/"src/models/exp003_adapters.py")},
                    processor={p.name:file_sha256(p) for p in a.model_dir.glob("*.json")})
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = L.load_state(state_path)
        if not state_path.exists():
            require(not any(p.name != ".lock" for p in dest.iterdir()), "require an empty new directory")
            state.update(identity=identity, seed=42, systems=list(NEW))
            L.save_state_atomic(state_path, state)
        require(state.get("identity") == identity, "resume identity mismatch")
        schema.write_text(json.dumps(extended_schema(), indent=2), encoding="utf8")
        validator = RC._load_validator(schema)
        have = Counter()
        if pred.exists():
            for r in RC._read_jsonl(pred):
                have[(r["fold_id"],r["system"])] += 1
        for f, ids in plans.items():
            for system, variant in zip(NEW, ("V1", a.ours)):
                key = L.state_key(f, system, 42)
                ck = L.resolve_ckpt_dir(dest/"checkpoints", f, system)
                if L.is_done(state, key):
                    unit = state["completed"][key]
                    require(have[(f,system)] == len(ids[2]) and unit["best_sha256"] == file_sha256(ck/"best.pt"),
                            f"completed unit drift: {key}")
                    if unit["gated"]:
                        require(file_sha256(ck/"stopgate.pt") == unit["gate_sha256"], "gate changed")
                    continue
                rows, info = run_unit(f, system, variant, ids, manifest, paths, proc, words,
                                      cfg, ck, system == "Ours" and a.stopgate)
                require([r["utt_id"] for r in rows] == ids[2], "test IDs drift")
                for row in rows:
                    RC._validate_row(validator, row)
                L.append_predictions_atomic(pred, rows)
                state["completed"][key] = dict(info, n_utterances=len(rows), fold_id=f, system=system)
                L.save_state_atomic(state_path, state)
                print(f"[done] {key} n={len(rows)}", flush=True)
        check_archive(pred, NEW, plans, manifest)
        out = RC.recompute_full([a.old_preds, pred], FOLDS, a.manifest, a.vocab,
                                systems=OLD+NEW, expect_total=68616, expect_seed=42, schema_path=schema)
        D._atomic_json(dest/"recompute_6systems.json", out)
        print(f"[{out['status']}] {out['n_rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
