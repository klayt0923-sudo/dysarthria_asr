# EXP003 Wallbreakers W1/W2/W3 — 2-fold Results (de-identified)

- code commit `280355ad08e65e1b4b1539b9fa74c3f1701c0da3`; config_sha256 `1a09b5e4121cdb1813845a1c75d0f103080b3aea52b7c1afc4011cc432edb411`; base `6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066`; folds fold_05 + fold_08; seed 42; bf16 train, FP32 master/val; LoRA lr=1e-4 wd=0.01; full-FT/EncOnly/DecOnly lr=1e-5 wd=0.01; V1_p8 patience=8 (V1 model unchanged); strict metadata + trainable-key restore; no MoE collapse trigger; EOS sweep δ={0,3,4,5}.

## 0) Execution status

- units: total=6 complete=6 trained_diag_missing=0 pending=0

| fold | variant | status | best/final/loaded | params | val_ce | patient WER | control WER | peak MB | elapsed s | validated | cleanup | diag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fold_05 | W1 | COMPLETE | 1464/3660/1464 | 4279680 | 0.3707 | 0.5310 | 0.0620 | 4512.4 | 2098.1 | True | True | True |
| fold_05 | W2 | COMPLETE | 3660/5856/3660 | 4482432 | 0.3978 | 0.4128 | 0.0252 | 5299.0 | 3462.4 | True | True | True |
| fold_05 | W3 | COMPLETE | 1464/3660/1464 | 4441104 | 0.3672 | 0.5436 | 0.0640 | 4905.0 | 3022.7 | True | True | True |
| fold_08 | W1 | COMPLETE | 1830/4026/1830 | 4279680 | 0.3993 | 0.5862 | 0.0601 | 4512.4 | 2320.2 | True | True | True |
| fold_08 | W2 | COMPLETE | 2928/5124/2928 | 4482432 | 0.4249 | 0.5271 | 0.0291 | 5299.0 | 3023.0 | True | True | True |
| fold_08 | W3 | COMPLETE | 1830/4026/1830 | 4441104 | 0.3945 | 0.5824 | 0.0640 | 4905.0 | 3341.3 | True | True | True |

**Pending**: none — all 6 units completed, validated and diagnosed.

## 0. Metrics at δ=0.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 0.5586 | 0.4704 | 0.5586 | 0.0610 | 0.0232 | 50.39/0.82/4.65 | 520/8.5/48 | 48.68 | 0.15 | 1.37 | 0.29 | 0.10 |
| W2 | 0.4700 | 0.4086 | 0.4700 | 0.0271 | 0.0089 | 42.64/0.48/3.88 | 440/5/40 | 56.81 | 0.00 | 0.83 | 0.10 | 0.05 |
| W3 | 0.5630 | 0.4978 | 0.5630 | 0.0640 | 0.0238 | 49.95/0.97/5.38 | 515.5/10/55.5 | 49.02 | 0.34 | 1.62 | 0.39 | 0.10 |

## 3. Metrics at δ=3.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 0.5233 | 0.4361 | 0.5233 | 0.0606 | 0.0239 | 50.63/1.07/0.63 | 522.5/11/6.5 | 48.28 | 0.25 | 0.54 | 0.10 | 0.00 |
| W2 | 0.4370 | 0.3917 | 0.4370 | 0.0271 | 0.0089 | 42.83/0.58/0.29 | 442/6/3 | 56.57 | 0.00 | 0.29 | 0.00 | 0.00 |
| W3 | 0.5194 | 0.4495 | 0.5194 | 0.0630 | 0.0244 | 50.00/1.07/0.87 | 516/11/9 | 48.92 | 0.34 | 0.64 | 0.10 | 0.00 |

## 4. Metrics at δ=4.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 0.5223 | 0.4377 | 0.5223 | 0.0615 | 0.0253 | 50.73/1.16/0.34 | 523.5/12/3.5 | 48.09 | 0.25 | 0.29 | 0.05 | 0.00 |
| W2 | 0.4380 | 0.3908 | 0.4380 | 0.0271 | 0.0094 | 42.97/0.58/0.24 | 443.5/6/2.5 | 56.42 | 0.00 | 0.25 | 0.00 | 0.00 |
| W3 | 0.5189 | 0.4398 | 0.5189 | 0.0630 | 0.0255 | 50.15/1.26/0.48 | 517.5/13/5 | 48.63 | 0.34 | 0.49 | 0.00 | 0.00 |

## 5. Metrics at δ=5.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 0.5237 | 0.4423 | 0.5237 | 0.0640 | 0.0274 | 50.97/1.21/0.19 | 526/12.5/2 | 47.79 | 0.25 | 0.15 | 0.05 | 0.00 |
| W2 | 0.4394 | 0.3885 | 0.4394 | 0.0276 | 0.0096 | 43.22/0.58/0.15 | 446/6/1.5 | 56.18 | 0.00 | 0.15 | 0.00 | 0.00 |
| W3 | 0.5203 | 0.4335 | 0.5203 | 0.0654 | 0.0292 | 50.48/1.31/0.24 | 521/13.5/2.5 | 48.24 | 0.34 | 0.25 | 0.00 | 0.00 |

## 4. EOS response curves & side effects (δ=0 -> δ=3/5)

| variant | patient WER δ0/δ3/δ4/δ5 | patient CER δ0/δ3/δ4/δ5 | control WER δ0/δ3/δ4/δ5 | δ3 gain pp | δ4 gain pp | δ5 gain pp | δ3 S/D/I Δpp | δ5 S/D/I Δpp | δ3 CER Δ | δ5 CER Δ | δ3 exact Δpp | δ5 exact Δpp | δ3 multi_ins Δpp | δ5 multi_ins Δpp | δ3 empty Δpp | δ5 empty Δpp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1 | — | 0.4704/0.4361/0.4377/0.4423 | 0.0610/0.0606/0.0615/0.0640 | 3.54 | 3.63 | 3.49 | +0.24/+0.24/-4.02 | +0.58/+0.39/-4.46 | -0.0342 | -0.0281 | -0.39 | -0.88 | -0.20 | -0.25 | +0.10 | +0.10 |
| W2 | — | 0.4086/0.3917/0.3908/0.3885 | 0.0271/0.0271/0.0271/0.0276 | 3.29 | 3.20 | 3.05 | +0.19/+0.10/-3.59 | +0.58/+0.10/-3.73 | -0.0169 | -0.0201 | -0.25 | -0.64 | -0.10 | -0.10 | +0.00 | +0.00 |
| W3 | — | 0.4978/0.4495/0.4398/0.4335 | 0.0640/0.0630/0.0630/0.0654 | 4.36 | 4.41 | 4.26 | +0.05/+0.10/-4.51 | +0.53/+0.34/-5.14 | -0.0483 | -0.0643 | -0.10 | -0.78 | -0.29 | -0.39 | +0.00 | +0.00 |

## 5. Strata summary (patient WER at δ=0 / δ=3)

| variant | Radio δ0/δ3 | UW δ0/δ3 | >=3.5s δ0/δ3 | mild δ0/δ3 | moderate δ0/δ3 | severe δ0/δ3 | profound δ0/δ3 | control δ0/δ3 |
|---|---|---|---|---|---|---|---|---|
| W1 | 0.4537/0.4583 | 0.6275/0.6176 | 0.6379/0.5629 | 0.1221/0.1105 | 0.4477/0.4477 | 0.7248/0.7171 | 0.9399/0.8178 | 0.0610/0.0606 |
| W2 | 0.3426/0.3426 | 0.4767/0.4792 | 0.5980/0.4570 | 0.0678/0.0678 | 0.4205/0.2946 | 0.6337/0.6298 | 0.7578/0.7558 | 0.0271/0.0271 |
| W3 | 0.4537/0.4352 | 0.6409/0.6152 | 0.6784/0.5799 | 0.1395/0.1260 | 0.4419/0.4302 | 0.7229/0.7035 | 0.9477/0.8178 | 0.0640/0.0630 |

Anonymous per-speaker WER δ0/δ3 (all 10 units; full data in JSON `strata_delta0_delta3[*].per_speaker`):

| fold | spk_anon | severity | cohort | n | V1_p8 δ0/δ3 | B3_d1 δ0/δ3 | FT_EncOnly δ0/δ3 | FT_DecOnly δ0/δ3 | V1_r32 δ0/δ3 |
|---|---|---|---|---|---|---|---|---|---|
| fold_05 | SPK_008 | control | control | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_05 | SPK_010 | control | control | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_05 | SPK_013 | profound | dysarthric | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_05 | SPK_019 | mild | dysarthric | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_08 | SPK_007 | severe | dysarthric | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_08 | SPK_011 | control | control | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_08 | SPK_014 | control | control | 510 | —/— | —/— | —/— | —/— | —/— |
| fold_08 | SPK_023 | moderate | dysarthric | 510 | —/— | —/— | —/— | —/— | —/— |

## 6. Reference: prior r10 bf16 variants at δ=0/3/4/5 (2-fold patient WER, from day report)

| variant | δ=0 | δ=3 | δ=5 |
|---|---|---|---|
| V1 | 0.6366 | 0.5300 | 0.5233 | 0.5208 |
| X1_F1 | 0.5567 | 0.5102 | 0.5063 | 0.5063 |
| X2_F1 | 0.5407 | 0.5092 | 0.5034 | 0.5029 |
| S8_C12 | 0.6047 | 0.5111 | 0.5039 | 0.5019 |

## 7. Fold-direction conflicts among loc variants (patient WER ordering sign flips fold_05 vs fold_08)

- count: **4**

```json
[
  {
    "delta": 0.0,
    "pair": [
      "W1",
      "W3"
    ],
    "fold_05_diff": -0.012597,
    "fold_08_diff": 0.003876
  },
  {
    "delta": 3.0,
    "pair": [
      "W1",
      "W3"
    ],
    "fold_05_diff": -0.007752,
    "fold_08_diff": 0.015504
  },
  {
    "delta": 4.0,
    "pair": [
      "W1",
      "W3"
    ],
    "fold_05_diff": -0.003876,
    "fold_08_diff": 0.010659
  },
  {
    "delta": 5.0,
    "pair": [
      "W1",
      "W3"
    ],
    "fold_05_diff": -0.002907,
    "fold_08_diff": 0.00969
  }
]
```

## 8. Notes

- All 10 units use the same deterministic per-epoch shuffle, whitelist pre-audio validation, strict metadata restore, FP32 eval/generate(64); V1_p8 differs from V1 only by patience 8 vs 4. Full-FT variants optimizer lr=1e-5 wd=0.01; FT_EncOnly strictly freezes decoder+proj_out (tied weight frozen); FT_DecOnly strictly freezes encoder and dedupes tied decoder embedding/proj_out weight; V1_r32 uses r=32 alpha=64 on the exact V1 target modules (12,976,128 params); all loc variants do not trigger MoE collapse detection.
- ckpt.pt optimizer state stripped after unit validation; best.pt retained for all units.
- No raw transcript/audio/real speaker IDs; anonymous SPK_xxx only; outer test/Block-2 never accessed.
