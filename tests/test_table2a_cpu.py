"""CPU tests for the independent Table 2A baseline runner (no network/GPU)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.eval import dsr_metrics as M  # noqa: E402
from src.train import run_table2a_baselines as T2A  # noqa: E402


def test_text_normalization_and_wer_cer_consistency():
    refs = ["alpha", "can't stop", "one two three", "hello"]
    hyps = ["alfa", "cant stop", "one two", "hello there"]
    items = []
    for i, (r, h) in enumerate(zip(refs, hyps)):
        items.append({"utt_id": f"u{i}", "word": r, "speaker": "SPK_001" if i < 2 else "SPK_002",
                      "cohort": "dysarthric", "severity": "severe"})
    gen = {f"u{i}": h for i, h in enumerate(hyps)}
    rows = T2A.score_rows(gen, items)
    assert len(rows) == 4
    for it, row in zip(items, rows):
        ref_n = M.dsr_normalize(it["word"])
        hyp_n = M.dsr_normalize(gen[it["utt_id"]])
        word_edits, _ = M.wer_counts(ref_n, hyp_n)
        assert row["word_edits"] == word_edits
        assert row["S"] + row["D"] + row["I"] == word_edits
        assert row["char_edits"] == M.cer_counts(ref_n, hyp_n)[0]
        assert row["exact"] == (word_edits == 0)
    summ = T2A.summarize_hyps(gen, items)
    assert summ["patient_macro_wer"] == pytest.approx(summ["patient"]["macro_speaker_wer"])
    # pooled counts equal direct metric counts over all patient utterances
    ref_w = sum(len(M.dsr_normalize(it["word"]).split()) for it in items)
    p = summ["patient"]
    assert p["n_utterances"] == 4
    assert p["S"] + p["D"] + p["I"] == round(p["wer_pooled"] * p["ref_words"])
    assert p["ref_words"] == ref_w
    c = summ["control"]
    assert c["n_utterances"] == 0
    # empty / multi-insertion / repeat metrics on controlled cases
    hyps2 = {"u0": "", "u1": "stop stop stop", "u2": "one x y z two",
             "u3": "hello"}
    r2 = T2A.score_rows(hyps2, items)
    assert r2[0]["empty"] and r2[0]["word_edits"] >= 1
    assert r2[1]["repeat3"] is True
    assert r2[2]["multi_ins"] is True


def test_ctc_char_alignment_matches_vocab_and_no_unk():
    # stable deterministic unique ids for letters (same layout as HF CTC vocab)
    letters = "ETAONIHSRDLUMWCFGYPVBKXJQZ"
    assert len(letters) == 26
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "'": 27}
    for i, ch in enumerate(letters):
        vocab[ch] = 5 + i
    unk = vocab["<unk>"]
    ids = T2A.ctc_encode_text("Can't stop", vocab, unk)
    assert ids and unk not in ids
    assert vocab["|"] in ids
    ids2 = T2A.ctc_encode_text("alpha", vocab, unk)
    assert all(vocab[ch] for ch in "ALPHA")
    # every normalized word form observed in the corpus style encodes without unk
    for w in ("zero", "seven", "can't", "one two", "book", "alpha", "catholic"):
        enc = T2A.ctc_encode_text(w, vocab, unk)
        assert enc and unk not in enc
    with pytest.raises(ValueError):
        T2A.ctc_encode_text("x9", vocab, unk)
    with pytest.raises(ValueError):
        T2A.ctc_encode_text("   ", vocab, unk)
    # decode: collapse repeats, drop blanks, "|" -> space, normalized lower
    id_to_token = {v: k for k, v in vocab.items()}
    seq = [vocab["A"], vocab["A"], 0, vocab["L"], vocab["P"], vocab["H"],
           vocab["A"], vocab["|"], vocab["B"], vocab["O"], 0, vocab["O"], vocab["K"]]
    assert T2A.decode_ctc_ids(seq, id_to_token) == "alpha book"


def test_dynamic_padding_mask_not_whisper_30s():
    w1 = torch.ones(5)
    w2 = torch.ones(3) * 2
    wav, mask, lengths = T2A.ctc_collate([w1, w2])
    assert wav.shape == (2, 5)
    assert mask.shape == (2, 5)
    assert lengths.tolist() == [5, 3]
    assert mask[0].sum().item() == 5 and mask[1].sum().item() == 3
    assert wav[1, 3:].abs().sum().item() == 0.0
    assert wav.shape[1] == 5  # dynamic max length, not 480000 (30s@16k)
    # out-length formula sanity for tiny masks
    assert lengths.max().item() == 5


def test_report_schema_and_deidentified_output(tmp_path):
    items = [{"utt_id": "u0", "word": "alpha", "speaker": "SPK_001",
              "cohort": "dysarthric", "severity": "mild"},
             {"utt_id": "u1", "word": "beta", "speaker": "SPK_002",
              "cohort": "control", "severity": "control"}]
    hyps = {"u0": "alfa", "u1": "beta"}
    summ = T2A.summarize_hyps(hyps, items)
    args = SimpleNamespace(model_id="openai/whisper-tiny.en", mode="zs",
                           fold="fold_05", hardware="Kaggle-T4", precision="fp16",
                           eos_deltas=(0.0, 3.0, 5.0))
    rep = T2A._base_report(args, "whisper", "greedy_generate64_eos_bias", 1000, 0,
                           1.25, 0, 0, 12.5, 3.0, {"0.0": summ})
    required = {"family", "model_id", "mode", "fold", "hardware", "precision",
                "decoding_mode", "total_params", "trainable_params", "trainable_pct",
                "val_loss", "best_step", "final_step", "peak_vram_mb", "elapsed_s",
                "patient_wer_delta0", "patient_wer_delta3", "patient_wer_delta5",
                "control_wer_delta0", "control_wer_delta3", "control_wer_delta5",
                "patient_cer_delta0", "patient_cer_delta3", "patient_cer_delta5",
                "deidentified"}
    assert required <= set(rep)
    assert rep["patient_wer_delta0"] == summ["patient_macro_wer"]
    assert rep["control_wer_delta0"] == summ["control_macro_wer"]
    assert rep["patient_wer_delta3"] is None and rep["patient_wer_delta5"] is None
    txt = json.dumps(rep, ensure_ascii=False)
    for raw in ("alpha", "beta", "alfa", "SPK_001", "SPK_002"):
        assert raw not in txt
    p = tmp_path / "r.json"
    p.write_text(txt, encoding="utf-8")
    assert json.loads(p.read_text(encoding="utf-8"))["deidentified"] is True


def test_whisper_lora_v1_structure_and_step0_equal():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(0)
    cfg = WhisperConfig(vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=2, decoder_attention_heads=2,
                        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80,
                        max_source_positions=1500, max_target_positions=128,
                        pad_token_id=2, eos_token_id=2, bos_token_id=1,
                        decoder_start_token_id=1, dropout=0.0, attention_dropout=0.0,
                        activation_dropout=0.0)
    base = WhisperForConditionalGeneration(cfg).eval()
    x = torch.randn(1, 80, 3000)
    ids = torch.tensor([[1, 5, 6]])
    with torch.no_grad():
        bl = base(input_features=x, decoder_input_ids=ids).logits
    torch.manual_seed(0)
    m = WhisperForConditionalGeneration(cfg)
    T2A.inject_whisper_lora(m)
    m.eval()
    with torch.no_grad():
        lg = m(input_features=x, decoder_input_ids=ids).logits
    assert float((lg - bl).abs().max()) == 0.0
    n_targets = 0
    for name, mod in m.named_modules():
        if isinstance(mod, T2A.LoRALinear):
            assert mod.r == 8 and abs(mod.scaling - 2.0) < 1e-9
            n_targets += 1
        elif isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in T2A.LORA_TARGETS:
            raise AssertionError(f"unwrapped V1 target {name}")
    assert n_targets == 16  # tiny: 6 encoder + 10 decoder V1 targets
    total, trainable = T2A.param_counts(m)
    assert total > 0 and trainable > 0
    lora_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert trainable == lora_params
    # deterministic epoch shuffle + cosine warmup scheduler helper
    ids_a = T2A.epoch_order(["a", "b", "c", "d", "e"], 42, 0)
    assert ids_a == T2A.epoch_order(["a", "b", "c", "d", "e"], 42, 0)
    assert ids_a != T2A.epoch_order(["a", "b", "c", "d", "e"], 42, 1)
    assert T2A.lr_scale(0, 100, 0.10) > 0
    assert T2A.lr_scale(99, 100, 0.10) < 1e-3
    assert T2A.lr_scale(55, 100, 0.10) == pytest.approx(0.5, abs=0.02)


def test_ctc_new_char_head_vocab_and_optimizer_groups():
    tok = T2A.SimpleCTCTokenizer()
    vocab = tok.get_vocab()
    assert len(vocab) == 32 and vocab["<pad>"] == 0 and vocab["<unk>"] == 3
    assert vocab["|"] == 4 and vocab["Z"] == 31
    for w in ("zero", "can't", "one two", "alpha", "catholic", "book"):
        ids = T2A.ctc_encode_text(w, vocab, tok.unk_token_id)
        assert ids and tok.unk_token_id not in ids
    class DummyCTC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.lm_head = torch.nn.Linear(4, 32)
    m = DummyCTC()
    T2A.reinit_ctc_head(m, 32)
    assert m.lm_head.out_features == 32
    assert torch.isfinite(m.lm_head.weight).all()
    opt = T2A.build_ctc_optimizer(m, True, backbone_lr=3e-5, head_lr=1e-4,
                                  weight_decay=0.01, betas=(0.9, 0.999))
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    head_ids = {id(p) for p in m.lm_head.parameters()}
    assert {id(p) for p in opt.param_groups[1]["params"]} == head_ids
    opt_reuse = T2A.build_ctc_optimizer(m, False, backbone_lr=1e-5, weight_decay=0.01)
    assert len(opt_reuse.param_groups) == 1
    assert opt_reuse.param_groups[0]["lr"] == pytest.approx(1e-5)


def test_unit_best_path_unique_for_concurrent_folds_and_modes(tmp_path):
    a = T2A.unit_best_path(tmp_path, "whisper", "openai/whisper-small.en", "fold_05", "lora")
    b = T2A.unit_best_path(tmp_path, "whisper", "openai/whisper-small.en", "fold_08", "lora")
    c = T2A.unit_best_path(tmp_path, "whisper", "openai/whisper-small.en", "fold_05", "zs")
    assert a != b and a != c and b != c
    assert a.name.startswith(".best_whisper_openai__whisper-small.en_fold_05_lora")
