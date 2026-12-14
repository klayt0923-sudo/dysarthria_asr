# Gate C — deviation log

Deviations between the frozen spec and what actually executed, recorded while Gate C
Phase 1 is running. Each entry states the evidence, the decision and what the Gate C
receipt must say.

---

## D-1 — B1 selects its stopping point on the **mixed** validation loss

**Spec.** `EXP001_SPEC_v1.3.md` §2: "`B1` 的验证与选点**严格只用 2 位对照**".

**Implementation.** `src/train/run_loso_exp001.py::train_and_evaluate` builds
`val_ids` once per fold (the fold's 2 patients + 2 controls) and `evaluate()` returns
`val_loss(val_ids)` for **every** system. `Engine.run` uses that number for
`best_val_loss` and early-stopping patience, so B1's stopping point is decided by the
mixed loss. Its C0-4 diagnostics stay control-only, but `meta["selected_by"]` is
written as `"control-only validation (B1)"`, which is wrong as worded.

**Evidence.** `fold_00|B1|42` recorded `best_eval = 1.731064` after 4.5 epochs, while
the control-only token-weighted loss is an order of magnitude lower at a comparable
point (`fold_00|B2|42` C0-4 reports 0.52 at step 2745). 1.73 is the mixed quantity.
The run's stopping epochs are B1 4.5, B2 6.494, B3 3.497 — all decided by that metric.

**Decision** (authorization round, 2026-12-13, option A). Keep the implementation as
it ran; do **not** re-run B1; record the deviation here and amend the spec in v1.4.
Rationale: `fold_00` B1 already completed under this rule, so changing it for
`fold_01..14` would make the 15 folds inconsistent — worse than one documented
deviation.

**Consequence for the receipt.** State explicitly that B1 was stopped/selected on the
mixed validation loss; keep reporting B1's C0-4 diagnostics as control-only; the
early-stopping epoch count for B1 carries this deviation.

**v1.4 amendment (proposed).** §2 becomes: "`B1` 的验证与选点使用与 `B2` 相同的混合
验证集 Loss；C0-4 仍只在 2 位对照上计算。`B2_ctrl_val_diag` 仅作诊断，不参与选点。"

---

## D-2 — validation dedup (applied at the Stage C1/C2 boundary)

**Change.** `evaluate()` ran the mixed pass over all 3,060 validation utterances and
then forwarded each control speaker again (2 x 765) so C0-4 could have its own
losses. `run_loso_exp001.evaluate_validation()` forwards every utterance once and
reuses the control speakers' pass for both the mixed metric and C0-4:
**4,590 -> 3,060 forwards per evaluation (-33%)**.

**Neutrality.** `scripts/ab_validation.py` A/Bs the new function against a verbatim
copy of the pre-patch code (`d80b004`) on the same weights (`fold_00|B2|42` snapshot
at `global_step = 2745`), the same fold_00 validation ids and the same feature cache.
GPU, `CUDA_VISIBLE_DEVICES=1`, full 3,060-utterance validation set:

| quantity | old | new | delta |
|---|---|---|---|
| forwards per evaluation | 4,590 | 3,060 | -33% |
| mixed validation loss | 1.2264911939831566 | 1.2264912042335574 | **1.03e-08** |
| `SPK_016` loss / WER | 0.07451761742946386 / 0.0815006468305304 | identical | **0.0** |
| `SPK_021` loss / WER | 0.11756898610021399 / 0.1034928848641656 | identical | **0.0** |
| C0-4 token-weighted loss | — | — | **0.0** |
| decoded hypotheses | — | — | identical |

The only moving number is the mixed validation loss, and only in its last float32
bits: the same token-weighted mean, reassociated per speaker. Per-speaker losses,
WERs, hypotheses and every C0-4 field are bit-identical. Evaluation stays **fp32** —
no bf16 evaluation was introduced.

**Scope.** `fold_00` ran entirely on the pre-dedup path, so its recorded numbers come
from the original implementation. `fold_01..fold_14` run on the deduped path.
