#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage C1 gate: ten fail-closed checks on ``fold_00`` before Stage C2 opens.

Stage C1 is one fold (``B0``-``B3``).  Nothing about it is a scientific result; it
exists so that a broken trainer is caught after ~4 GPU-hours instead of after 15
folds.  Every check below reads only artefacts that already landed on disk:

    progress_state.json      ledger written after each (fold, system)
    predictions_seed42.*     idempotent prediction rows
    ckpt_state/<fold>/<sys>/ 0.5-epoch snapshots + state.json
    dsr_vocab_freq.csv.gz    the closed-lexicon word list

If any check fails the script exits 1 so ``run_phase1.sh`` stops before Stage C2.
Usage:

    python scripts/gate_c1_fold00_checks.py \
        --state  <EXTERNAL>/exp001_gate_c_phase1/progress_state.json \
        --preds  <EXTERNAL>/exp001_gate_c_phase1/predictions_seed42.jsonl.gz \
        --ckpt-root <EXTERNAL>/exp001_gate_c_phase1/ckpt_state \
        --lexicon experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
        --out    <EXTERNAL>/exp001_gate_c_phase1/stage_c1_gate.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.eval import dsr_metrics as M  # noqa: E402

N_CHECKS = 10


def load_state(path):
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_lexicon(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return {r["word"] for r in csv.DictReader(fh) if r.get("word")}


def pooled_wer(rows):
    edits = sum(int(r.get("edits_word", 0)) for r in rows)
    refs = sum(int(r.get("n_ref_words", 0)) for r in rows)
    return (edits / refs) if refs else float("inf")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage C1 (fold_00) ten-check gate")
    ap.add_argument("--state", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--fold", default="fold_00")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", default="B0,B1,B2,B3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    fold, seed = args.fold, int(args.seed)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    trained = [s for s in systems if s != "B0"]
    ckpt_root = Path(args.ckpt_root)

    state = load_state(args.state)
    completed = (state or {}).get("completed") or {}
    rows = load_rows(args.preds)
    fold_rows = {(r.get("system"), r.get("utt_id")): r for r in rows
                 if r.get("fold_id") == fold and int(r.get("seed", -1)) == seed}
    by_system = {s: [r for (sy, _u), r in fold_rows.items() if sy == s] for s in systems}

    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)[:200]})

    # 1 -- the ledger proves every arm finished for this fold
    keys = [f"{fold}|{s}|{seed}" for s in systems]
    missing = [k for k in keys if k not in completed]
    check("ledger records all four arms for the fold", not missing,
          f"missing {missing}" if missing else f"{len(keys)} keys present")

    # 2 -- each arm actually wrote predictions
    empty = [s for s in systems if not by_system.get(s)]
    check("every arm wrote prediction rows", not empty,
          f"empty {empty}" if empty else {s: len(by_system[s]) for s in systems})

    # 3 -- arms scored the same utterances, and the count matches the ledger
    sets = {s: {r["utt_id"] for r in by_system.get(s, [])} for s in systems}
    ref = sets.get(systems[0], set())
    parity = all(sets.get(s) == ref for s in systems) and len(ref) > 0
    ledger_n = {s: (completed.get(f"{fold}|{s}|{seed}") or {}).get("n_utterances")
                for s in systems}
    same_n = parity and all(ledger_n.get(s) == len(ref) for s in systems)
    check("arms share one utterance set equal to the ledger count", same_n,
          f"n={len(ref)} ledger={ledger_n}" if parity else "utterance sets differ")

    # 4 -- scoring fields are populated
    bad = []
    for s in systems:
        for r in by_system.get(s, []):
            if not r.get("ref_norm") or r.get("hyp_norm") is None \
                    or not r.get("hyp_closed_norm") or int(r.get("n_ref_chars", 0)) <= 0:
                bad.append((s, r.get("utt_id")))
                break
    check("scoring fields are populated", not bad, f"first bad row per arm: {bad}" if bad else "")

    # 5 -- error rates are finite and sane; the zero-shot arm is not silent
    wers, degenerate = {}, []
    for s in systems:
        rr = by_system.get(s, [])
        w = pooled_wer(rr) if rr else float("inf")
        wers[s] = w
        if not math.isfinite(w) or w < 0.0 or w > 2.0:
            degenerate.append(s)
        if s == "B0" and rr:
            silent = sum(1 for r in rr if not (r.get("hyp_norm") or "").strip())
            if silent > 0.2 * len(rr):
                degenerate.append("B0-silent")
    check("pooled word error rates are finite and in range", not degenerate,
          {k: round(v, 4) for k, v in wers.items()} if not degenerate else f"bad {degenerate}")

    # 6 -- the constrained decoder never left the lexicon. The frozen word list is
    # stored in surface form ("able-bodied") while predictions are normalised
    # ("able bodied"), so both sides go through dsr-norm-v1.1 -- the same comparison
    # the trainer itself makes before it writes a row.
    lexicon = {M.dsr_normalize(w) for w in load_lexicon(args.lexicon)}
    escaped = sorted({r.get("hyp_closed_norm") for s in systems
                      for r in by_system.get(s, [])
                      if r.get("hyp_closed_norm") and r["hyp_closed_norm"] not in lexicon})
    check("closed decode stayed inside the frozen lexicon", not escaped,
          f"escaped {escaped[:5]}" if escaped else f"{len(lexicon)} normalised words")

    # 7 -- snapshots were wired for every trained arm. A *completed* unit has its
    # snapshot deleted on purpose (SPEC v1.3 §6: temporary checkpoints are cleaned
    # after evaluation), so demanding the file for it would fail by design; what
    # must hold is that the ckpt directory was configured (ledger ckpt_used) and
    # that any unit still unfinished keeps the snapshot resume would read.
    ckpt_state, no_ckpt = {}, []
    for s in trained:
        d = ckpt_root / fold / s
        f = d / "ckpt.pt"
        step, exists = 0, f.exists()
        sj = d / "state.json"
        if sj.exists():
            try:
                step = int(json.loads(sj.read_text(encoding="utf-8")).get("global_step", 0))
            except Exception:  # noqa: BLE001
                step = 0
        entry = completed.get(f"{fold}|{s}|{seed}") or {}
        wired = bool(entry.get("ckpt_used"))
        finished = bool(entry)
        ckpt_state[s] = {"ckpt_used": wired, "finished": finished,
                         "ckpt_pt": exists, "global_step": step}
        if not wired or (not finished and not exists):
            no_ckpt.append(s)
    check("snapshot wiring is armed for every trained arm", not no_ckpt,
          f"unwired {no_ckpt}" if no_ckpt else ckpt_state)

    # 8 -- training really ran (not an instant early stop on a frozen model)
    idle = []
    for s in trained:
        e = completed.get(f"{fold}|{s}|{seed}") or {}
        best = e.get("best_eval")
        if not isinstance(e.get("epochs_run"), (int, float)) or float(e["epochs_run"]) <= 0 \
                or best is None or not math.isfinite(float(best)) \
                or not float(e.get("elapsed_s", 0)) > 0:
            idle.append(s)
    check("trained arms ran at least one epoch with a finite best eval", not idle,
          f"idle {idle}" if idle else
          {s: (completed.get(f"{fold}|{s}|{seed}") or {}).get("epochs_run") for s in trained})

    # 9 -- C0-4 control diagnostics survived into the ledger
    diag_bad, diag_summary = [], {}
    for s in trained:
        d = (completed.get(f"{fold}|{s}|{seed}") or {}).get("b2_ctrl_val_diag")
        if not isinstance(d, dict):
            diag_bad.append(s)
            continue
        spk = d.get("speakers") or []
        diag_summary[s] = {"n_speakers": d.get("n_speakers"), "speakers": len(spk),
                           "tokens": d.get("total_target_tokens")}
        if not spk or d.get("n_speakers") != len(spk) \
                or any(not str(x).startswith("SPK_") for x in spk) \
                or int(d.get("total_target_tokens", 0) or 0) <= 0:
            diag_bad.append(s)
    check("C0-4 diagnostics kept real, distinct control speakers", not diag_bad,
          f"bad {diag_bad}" if diag_bad else diag_summary)

    # 10 -- idempotent merge: no duplicate rows, one seed
    seen, dup = set(), []
    for r in rows:
        k = (r.get("system"), r.get("fold_id"), r.get("utt_id"), r.get("seed"))
        if k in seen:
            dup.append(k)
        seen.add(k)
    seeds = sorted({int(r.get("seed", -1)) for r in rows})
    check("prediction rows are unique and single-seeded", not dup and seeds == [seed],
          f"dupes {len(dup)}; seeds {seeds}")

    n_passed = sum(1 for c in checks if c["passed"])
    payload = {
        "schema_version": "1.0",
        "suite_name": "stage_c1_fold00_gate",
        "fold": fold,
        "seed": seed,
        "systems": systems,
        "n_checks": len(checks),
        "n_passed": n_passed,
        "all_passed": n_passed == N_CHECKS and len(checks) == N_CHECKS,
        "checks": checks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_passed": n_passed, "n_checks": len(checks),
                      "all_passed": payload["all_passed"],
                      "failed": [c["name"] for c in checks if not c["passed"]]}, indent=2))
    if len(checks) != N_CHECKS:
        print(f"hard assert: expected {N_CHECKS} checks, built {len(checks)}", file=sys.stderr)
        return 2
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
