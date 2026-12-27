"""Read-only verification. Run from repo root: python check_w2_d1.py /path/to/wall-root"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def audit(root, report):
    raw = json.loads(report.read_text(encoding="utf-8"))
    units = root / "units" if (root / "units").is_dir() else root
    ex = {(u["fold"], u["variant"]):u for u in raw["execution_table"]}
    check(len(ex) == len(raw["execution_table"]) == 6, "expected six distinct units")
    slices = {}
    results = []
    for (fold, v), agg in sorted(ex.items()):
        key = fold + "__" + v
        path = units / key
        d = json.loads((path / "d1_report.json").read_text(encoding="utf-8"))
        val, r = d["val"], d["restore"]
        check((d["fold"],d["variant"],d["seed"]) == (fold,v,42), key+" identity")
        check(d["base_sha256"] == raw["base_model_sha256"] and
              d["config_sha256"] == raw["config_sha256"], key+" data/model config")
        check(d["data_slice_sha256"] and slices.setdefault(fold,d["data_slice_sha256"]) ==
              d["data_slice_sha256"], key+" slice mismatch")
        check(r["best_step"] == r["loaded_best_step"] == agg["best_step"] ==
              agg["loaded_best_step"] == d["steps"]["best_step"] and
              r["final_step"] == agg["final_step"], key+" step mismatch")
        check(abs(val["val_ce_loss"]-agg["val_ce"]) <= 1.1e-6, key+" mixed CE mismatch")
        sp = val["per_speaker_wer"]
        rows = [a for a in raw["strata_delta0_delta3"][v]["delta0"]["per_speaker"]
                if a["fold"] == fold]
        check(len(rows) == len(sp) == 4 and set(sp) == {a["spk_anon"] for a in rows}, key+" speakers")
        for a in rows:
            s = sp[a["spk_anon"]]
            check(s["edits"] == sum(a[k] for k in ("S","D","I")) and
                  s["ref_words"] == 516 and s["utterance_count"] == a["n_utterances"] == 510,
                  key+" per-speaker denominator or edit mismatch")
        ck = path / "ckpt" / "best.pt"
        sha = "unavailable"
        if ck.is_file():
            h = hashlib.sha256()
            with ck.open("rb") as src:
                for block in iter(lambda: src.read(4*1024*1024),b""):
                    h.update(block)
            check(h.hexdigest() == r["best_sha256"], key+" best.pt SHA mismatch")
            sha = "matched"
        for field in ("val_patient_ce", "val_control_ce"):
            check(isinstance(val.get(field),(float,int)) and math.isfinite(val[field]),
                  key+" missing/nonfinite "+field)
        results.append(dict(unit=key, best_step=r["best_step"], best_sha256_check=sha,
                            mixed_ce=val["val_ce_loss"], patient_ce=val["val_patient_ce"],
                            control_ce=val["val_control_ce"]))
    return results

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--report",type=Path,default=Path("experiments/exp_003_v2/reports/wallbreakers_2fold.json"))
    args=ap.parse_args()
    result=audit(args.root,args.report)
    print(json.dumps(result,indent=2,allow_nan=False))
    if any(r["best_sha256_check"]!="matched" for r in result):
        print("Some best.pt files were missing. CE read from reports only.",file=sys.stderr)
        sys.exit(2)
