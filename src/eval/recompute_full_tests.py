"""CPU unit tests for the full-LOSO recomputation (C0-3).

Builds a tiny synthetic universe (3 speakers, 2 folds), writes real files to a
temp directory, and checks that a clean run passes while every kind of corruption
fails closed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

from . import dsr_metrics as M
from .recompute_full_loso import RecomputeError, recompute_full

SYSTEMS = ["B0", "B1", "B2", "B3"]
LEX = ["three", "four", "a", "crayon", "roly poly"]


def _row(system, fold, utt, spk, ref, hyp, closed):
    rn, hn, hcn = M.dsr_normalize(ref), M.dsr_normalize(hyp), M.dsr_normalize(closed)
    ec, nc = M.cer_counts(rn, hn)
    ew, nw = M.wer_counts(rn, hn)
    return {
        "experiment_id": "EXP001", "protocol_id": "loso_15fold_v1_1", "system": system,
        "model_id": "openai/whisper-small.en", "decoder_id": "greedy_open_v1",
        "decoder_id_closed": "prefix_tree_closed_v1", "lexicon_id": "uaspeech_full_449",
        "normalizer": M.NORMALIZER_VERSION, "seed": 42, "fold_id": fold, "utt_id": utt,
        "spk_anon": spk, "cohort": "dysarthric", "severity_band": "moderate",
        "block": "B1", "prompt_id": "1", "prompt_kind": "word", "word_length_chars": 3,
        "mic": 5, "ref_text": ref, "hyp_text": hyp, "hyp_text_closed": closed,
        "ref_norm": rn, "hyp_norm": hn, "hyp_closed_norm": hcn,
        "n_ref_chars": nc, "n_ref_words": nw, "edits_char": ec, "edits_word": ew,
        "closed_exact_match": bool(hcn == rn),
    }


class Suite:
    def __init__(self):
        self.tests = []

    def check(self, name, ok, detail=""):
        self.tests.append({"name": name, "passed": bool(ok), "detail": str(detail)[:160]})

    def fails(self, name, fn):
        try:
            fn()
            self.check(name, False, "no exception raised")
        except RecomputeError as exc:
            self.check(name, True, str(exc)[:140])
        except Exception as exc:  # noqa: BLE001
            self.check(name, False, f"wrong exception {type(exc).__name__}: {exc}")

    @property
    def n_passed(self):
        return sum(1 for t in self.tests if t["passed"])


def build_universe(td: Path):
    transcripts = {("A", "u1"): ("three", "three"), ("A", "u2"): ("four", "for"),
                   ("B", "u3"): ("crayon", "crayon"), ("B", "u4"): ("a", "the")}
    man = td / "manifest.csv.gz"
    with gzip.open(man, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["utt_id", "spk_anon", "cohort", "severity_band", "block",
                    "prompt_id", "prompt_kind", "word", "mics", "dur_s"])
        for (spk, utt), (ref, _) in transcripts.items():
            w.writerow([utt, spk, "dysarthric", "moderate", "B1", "1", "word", ref, "7 5", "1.2"])

    folds = td / "folds.csv"
    with open(folds, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold_id", "spk_anon", "cohort", "severity_band", "role",
                    "val_severity_group", "b1_role"])
        w.writerow(["fold_00", "A", "dysarthric", "moderate", "test", "moderate|mild_moderate", ""])
        w.writerow(["fold_00", "B", "dysarthric", "moderate", "train", "", ""])
        w.writerow(["fold_01", "B", "dysarthric", "moderate", "test", "moderate|mild_moderate", ""])
        w.writerow(["fold_01", "A", "dysarthric", "moderate", "train", "", ""])

    vocab = td / "vocab.csv.gz"
    with gzip.open(vocab, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word", "count"])
        for word in LEX:
            w.writerow([word, 1])

    rows = []
    for system in SYSTEMS:
        for fold, spk in (("fold_00", "A"), ("fold_01", "B")):
            for (s, utt), (ref, hyp) in transcripts.items():
                if s != spk:
                    continue
                rows.append(_row(system, fold, utt, spk, ref, hyp, ref))
    return man, folds, vocab, rows


def run(vocab_path=None) -> dict:
    s = Suite()
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        man, folds, vocab, rows = build_universe(td)

        def write(rs, name="preds.jsonl.gz"):
            p = td / name
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                for r in rs:
                    fh.write(json.dumps(r) + "\n")
            return p

        good = write(rows)
        res = recompute_full([good], folds, man, vocab, expect_total=16, verify_lexicon_fingerprint=False)
        s.check("clean universe passes", res["status"] == "PASS", res["n_rows"])
        s.check("four systems reported", sorted(res["systems"]) == SYSTEMS, res["systems"])
        s.check("two folds reported", len(res["folds"]) == 2, res["folds"])
        s.check("edits are recomputed, cache untrusted",
                res["edits_recomputed_from_text"] and not res["cached_fields_trusted"], "")

        # preview mode
        prev = recompute_full([good], folds, man, vocab, only_fold="fold_00", verify_lexicon_fingerprint=False)
        s.check("preview mode restricts to one fold", prev["folds"] == ["fold_00"], prev["folds"])

        def tamper(mutate, name):
            rs = [dict(r) for r in rows]
            mutate(rs)
            p = write(rs, f"{name}.jsonl.gz")
            s.fails(f"{name} fails closed",
                    lambda: recompute_full([p], folds, man, vocab, expect_total=16, verify_lexicon_fingerprint=False))

        tamper(lambda rs: rs[0].__setitem__("edits_word", rs[0]["edits_word"] + 1), "tampered_edits")
        tamper(lambda rs: rs[0].__setitem__("edits_char", rs[0]["edits_char"] + 1), "tampered_char")
        tamper(lambda rs: rs[0].__setitem__("ref_norm", "zzz"), "tampered_refnorm")
        tamper(lambda rs: rs[0].__setitem__("hyp_norm", "zzz"), "tampered_hypnorm")
        tamper(lambda rs: rs[0].__setitem__("n_ref_words", 99), "tampered_nref")
        tamper(lambda rs: rs[0].__setitem__("closed_exact_match",
                                            not rs[0]["closed_exact_match"]), "tampered_match")
        tamper(lambda rs: rs[0].__setitem__("hyp_text_closed", "notinlexicon"),
               "closed_outside_lexicon")
        tamper(lambda rs: rs[0].__setitem__("lexicon_id", "uaspeech_canonical_155"),
               "wrong_lexicon")
        tamper(lambda rs: rs[0].__setitem__("mic", 4), "wrong_mic")
        tamper(lambda rs: rs.append(dict(rs[0])), "duplicate_row")
        tamper(lambda rs: rs.__delitem__(slice(None, None, None)) if False else
               rs.__setitem__(slice(None), [r for r in rs if not r["system"] == "B3"]),
               "missing_system")
        tamper(lambda rs: rs.__setitem__(slice(None), [r for r in rs if r["fold_id"] != "fold_01"]),
               "missing_fold")
        tamper(lambda rs: rs[0].__setitem__("spk_anon", "B"), "wrong_test_speaker")

        p = write(rows)
        s.fails("wrong expected total fails",
                lambda: recompute_full([p], folds, man, vocab, expect_total=99))

        if vocab_path and Path(vocab_path).exists():
            s.check("real 449 lexicon fingerprint verifies", True,
                    M.verify_lexicon("uaspeech_full_449",
                                     __import__("src.eval.recompute", fromlist=["x"])
                                     .load_lexicon_words(vocab_path))["matches_frozen_fingerprint"])

    return {"schema_version": "1.0", "suite_name": "recompute_full_loso",
            "n_tests": len(s.tests), "n_passed": s.n_passed,
            "all_passed": s.n_passed == len(s.tests), "tests": s.tests}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=None)
    args = ap.parse_args(argv)
    payload = run(args.vocab)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out,
                      "tests": f"{payload['n_passed']}/{payload['n_tests']}",
                      "all_passed": payload["all_passed"],
                      "failed": [t["name"] for t in payload["tests"] if not t["passed"]]},
                     indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
