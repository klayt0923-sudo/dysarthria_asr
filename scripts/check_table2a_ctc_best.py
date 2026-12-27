"""Read-only. Reuse run_table2a_baselines --family ctc --mode ft args and the OLD --out-dir."""
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCTC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import run_table2a_baselines as T


@torch.no_grad()
def check(args, items):
    if args.family != "ctc" or args.mode != "ft":
        raise ValueError("expected --family ctc --mode ft")
    ck = T.unit_best_path(args.out_dir, args.family, args.model_id, args.fold, args.mode)
    rp = ck.with_name("table2a_" + ck.stem.removeprefix(".best_") + ".json")
    raw = json.loads(rp.read_text(encoding="utf-8"))
    for key in ("model_id", "family", "fold", "mode", "bundle_sha256"):
        if not raw.get(key) or raw[key] != getattr(args, key):
            raise ValueError("report mismatch: " + key)
    src, local = args.model_dir or args.model_id, bool(args.model_dir)
    arch, tok, _, fe = T._ctc_frontend(args.model_id, src, local)
    cfg = AutoConfig.from_pretrained(src, local_files_only=local)
    if cfg.model_type != arch:
        raise ValueError("wrong architecture")
    cfg.vocab_size, cfg.pad_token_id = 32, 0
    model = AutoModelForCTC.from_config(cfg).float()
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True)
    model._send_mask = bool(fe.return_attention_mask)
    model.requires_grad_(False).to(args.device).eval()
    inv = {i: t for t, i in tok.get_vocab().items()}

    def run(rows, waves, batch):
        pred, blank, nframes = {}, 0, 0
        for start in range(0, len(rows), batch):
            xs = rows[start:start+batch]
            z, n = T._ctc_forward(model, [waves[q["utt_id"]] for q in xs], args.device)
            if not bool(z.isfinite().all()):
                raise FloatingPointError("non-finite logits")
            for it, path, length in zip(xs, z.argmax(-1).tolist(), n.tolist(), strict=True):
                ids = path[:length]
                pred[it["utt_id"]] = T.decode_ctc_ids(ids, inv)
                blank += ids.count(0)
                nframes += length
        met = T.summarize_hyps(pred, rows)["control"]
        keys = ("n_utterances", "n_speakers", "ref_words", "S", "D", "I", "macro_speaker_wer",
                "macro_speaker_cer", "empty_rate", "S_pp", "D_pp", "I_pp")
        return pred, {k: met[k] for k in keys}, blank / nframes

    val = items["val"]
    ctl = [r for r in val if r["cohort"] == "control"]
    waves = {r["utt_id"]: T._native_wave(r["audio_path"], fe) for r in val}
    # Keep all validation rows in their exact original order for the reference pass.
    orig, orig_metrics, _ = run(val, waves, 8)
    ref = raw["metrics_by_delta"]["0.0"]["control"]
    ctl_rows = T.score_rows({r["utt_id"]: orig[r["utt_id"]] for r in ctl}, ctl)
    per_control = []
    for spk in sorted({r["spk"] for r in ctl_rows}):
        m = T._basic([r for r in ctl_rows if r["spk"] == spk])
        per_control.append({k: m[k] for k in ("n_utterances", "ref_words", "S", "D", "I")})
    checks = dict(arch=arch, fold=args.fold, best_step=raw["best_step"], final_step=raw["final_step"],
                  reported_control_wer=raw["control_wer_delta0"],
                  reported_control_cer=raw["control_cer_delta0"],
                  reported_patient_cer=raw["patient_cer_delta0"],
                  reported_control={k: ref[k] for k in ("n_utterances","n_speakers","ref_words","S","D","I")},
                  recomputed_per_control=per_control,
                  old_overflow_counter=raw.get("overflow_retries"), original_batch8=orig_metrics,
                  original_matches_report=(all(orig_metrics[k] == ref[k] for k in orig_metrics) and
                                           orig_metrics["macro_speaker_wer"] == raw["control_wer_delta0"]))
    by_length = sorted(val, key=lambda r: waves[r["utt_id"]].numel())
    for name, seq, bs in [("control_alone", ctl, 1), ("length_sorted8", by_length, 8)]:
        pred, met, blank = run(seq, waves, bs)
        met["control_changed_vs_original"] = sum(orig[r["utt_id"]] != pred[r["utt_id"]] for r in ctl)
        if bs == 1:
            met["control_blank_frame_ratio"] = round(blank,6)
        checks[name] = met
    train = [r for r in items["train"] if r["cohort"] == "control"]
    sample = random.Random(42).sample(train, min(len(train), 256))
    seen = {r["utt_id"]: T._native_wave(r["audio_path"], fe) for r in sample}
    _, checks["sampled_train_control_alone"], _ = run(sample, seen, 1)
    return checks


if __name__ == "__main__":
    args = T._parse_args()
    print(json.dumps(check(args, T.load_whitelist(args)), ensure_ascii=False, indent=2,
                     allow_nan=False))
