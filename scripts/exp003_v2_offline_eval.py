"""EXP003 v2.0 — read-only inspection / historical-best.pt (V0/V1) inference helper.

Read-only: never writes to the checkpoint or the repo.  CPU unit-tested this round;
not executed on real hardware here.

Functions:
  * weights_digest(model_state)        — deterministic SHA256 over sorted tensors
  * slicing_summary(model_state, ...)  — per-pattern key counts + digests
  * decode_config(payload)             — decoding config (max_new_tokens lock 64)
  * fp16_skip_check(payload)           — historical FP16 overflow/skip logic check
  * inspect_best_pt(path)              — combined report
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECTED_MAX_NEW_TOKENS = 64


def weights_digest(model_state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(model_state):
        v = model_state[k]
        h.update(k.encode("utf-8"))
        if isinstance(v, torch.Tensor):
            t = v.detach().to("cpu").contiguous()
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


def slicing_summary(model_state: dict, patterns=("lora_A", "lora_B", "router", "gate",
                                                 "expert")) -> dict:
    out = {}
    for pat in patterns:
        keys = [k for k in model_state if pat in k]
        sub = {k: model_state[k] for k in keys}
        out[pat] = {"n_keys": len(keys),
                    "n_params": int(sum(int(v.numel()) for v in sub.values()
                                        if isinstance(v, torch.Tensor))),
                    "digest": weights_digest(sub) if keys else None,
                    "sample_keys": sorted(keys)[:3]}
    return out


def decode_config(payload: dict) -> dict:
    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    state = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    for src in (args, state, payload):
        if isinstance(src.get("max_new_tokens"), int):
            mn = int(src["max_new_tokens"])
            return {"max_new_tokens": mn, "locked_64": mn == EXPECTED_MAX_NEW_TOKENS,
                    "num_beams": int(args.get("num_beams", 1)),
                    "do_sample": bool(args.get("do_sample", False)),
                    "source": "payload"}
    return {"max_new_tokens": None, "locked_64": None, "num_beams": 1,
            "do_sample": False, "source": "absent"}


def fp16_skip_check(payload: dict) -> dict:
    """Check historical FP16 step/skip bookkeeping from payload state (read-only)."""
    state = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    scaler = payload.get("scaler") if isinstance(payload.get("scaler"), dict) else None
    att = state.get("attempted_steps")
    suc = state.get("successful_steps")
    sk = state.get("overflow_skips")
    res = {"attempted_steps": att, "successful_steps": suc, "overflow_skips": sk,
           "scaler_present": scaler is not None,
           "scaler_scale": (scaler or {}).get("scale"),
           "growth_tracker": (scaler or {}).get("_growth_tracker"),
           "consistent": None, "notes": []}
    if att is not None and suc is not None and sk is not None:
        ok = (int(suc) + int(sk)) == int(att) and int(suc) >= 0 and int(sk) >= 0
        res["consistent"] = bool(ok)
        if not ok:
            res["notes"].append("successful_steps + overflow_skips != attempted_steps")
    else:
        res["notes"].append("v0.x ledger lacks attempted/successful/overflow counters")
    if scaler is not None and (scaler.get("_growth_tracker") or 0) > 0 and suc is not None:
        if int(scaler.get("_growth_tracker", 0)) > int(suc):
            res["notes"].append("scaler growth_tracker exceeds successful_steps")
            if res["consistent"] is None:
                res["consistent"] = False
            else:
                res["consistent"] = False
    return res


def inspect_best_pt(path) -> dict:
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("best.pt payload is not a dict")
    model_state = payload.get("model") or {}
    if not isinstance(model_state, dict) or not model_state:
        raise ValueError("best.pt has no model state_dict")
    return {"path": str(path),
            "state_keys": sorted(model_state.keys())[:8],
            "weights_digest": weights_digest(model_state),
            "slicing": slicing_summary(model_state),
            "decode": decode_config(payload),
            "fp16_skip": fp16_skip_check(payload),
            "has_dynamic_bias": any(k.endswith("dynamic_bias") for k in model_state)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--best-pt", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(inspect_best_pt(args.best_pt), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
