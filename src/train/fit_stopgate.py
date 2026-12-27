"""Standalone stage 2 for a restored W1/W2/W3 model. Only pass training IDs."""
from pathlib import Path
import math
import os

import torch

from src.models import exp003_eos_gate as EG
from src.train import run_exp003_v2 as V2
from src.train import run_exp003_v2_d1 as D1
from src.train.run_loso_exp001 import accum_micro_batches

# Proposed stage-2 values, separate from the stage-1 YAML.
EPOCHS = 3
LR = 3e-4


def gate_step(model, gate, opt, batch):
    device = gate.h.weight.device
    opt.zero_grad(set_to_none=True)
    if not 0 < len(batch) <= 16:
        raise ValueError("bad stage-2 effective batch")
    loss_sum = 0.
    for sub in accum_micro_batches(batch, 4):
        x = torch.stack([r["features"] for r in sub]).to(device)
        y = V2._pad_labels([r["labels"] for r in sub]).to(device)
        samples = [int(r["sample_count"]) for r in sub]
        # EG.training_loss averages utterances. Weight 4,4,4,3 by their actual sizes.
        loss = EG.training_loss(model, gate, x, samples, y) * (len(sub) / len(batch))
        loss.backward()
        loss_sum += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss_sum


def fit(model, tok, train_ids, batch_provider, path, *, best_sha256, fold, order_policy):
    """batch_provider(1..ceil(N/16)*3) -> list of D1 dicts. Caller has restored best.pt."""
    p = Path(path)
    device = next(model.parameters()).device
    if not best_sha256 or not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("require an identified teacher and unique training utterances")
    if getattr(model, "_v2_handle", {}).get("variant") not in ("W1", "W2", "W3", "W2_core", "V1_p8"):
        raise ValueError("stage 2 expects a W model")
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    D1.init_rng(42)
    gate = EG.StopGate(EG.lexical_ids(tok, model.config.vocab_size),
                       d=model.config.d_model, heads=model.config.decoder_attention_heads).to(device).float()
    if model.config.d_model == 768 and sum(q.numel() for q in gate.parameters()) != 149120:
        raise RuntimeError("unexpected StopGate size")
    meta = dict(fold=fold, teacher=best_sha256, epochs=EPOCHS, lr=LR, seed=42,
                batch=16, order=order_policy, gate_code=D1.sha256_file(EG.__file__),
                trainer=D1.sha256_file(__file__))
    if p.exists():
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck["meta"] != meta or not torch.equal(ck["gate"]["lexical"], gate.lexical.cpu()):
            raise ValueError("stage-2 identity mismatch")
        gate.load_state_dict(ck["gate"], strict=True)
        return gate.eval()
    opt = torch.optim.AdamW(gate.parameters(), lr=LR, weight_decay=.01, betas=(.9, .999))
    spe = math.ceil(len(train_ids) / 16)
    gate.train()
    for epoch in range(EPOCHS):
        pending = set(train_ids)
        total = 0.
        for j in range(spe):
            batch = batch_provider(1 + epoch*spe + j)
            if len(batch) != min(16, len(pending)):
                raise ValueError("missing examples or wrong tail batch")
            for row in batch:
                pending.remove(row["utt_id"])  # rejects repeats and out-of-split IDs
            total += gate_step(model, gate, opt, batch) * len(batch)
        if pending or not all(torch.isfinite(q).all() for q in gate.parameters()):
            raise RuntimeError("incomplete stage-2 epoch or nonfinite weights")
        print(f"[gate] {fold} epoch={epoch+1} steps={spe} loss={total/len(train_ids):.6f}", flush=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save({"gate": gate.state_dict(), "meta": meta}, tmp)
    os.replace(tmp, p)
    return gate.eval()
