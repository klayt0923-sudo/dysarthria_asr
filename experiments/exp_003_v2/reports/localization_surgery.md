# EXP003 Localization Surgery — Overnight Results (de-identified)

- code commit `ba28ea968c2aaeeac01a981e0b8f6e44c97ced28`; config_sha256 `1a09b5e4121cdb1813845a1c75d0f103080b3aea52b7c1afc4011cc432edb411`; base `6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066`; folds fold_05 + fold_08; seed 42; bf16 train, FP32 master/val; LoRA lr=1e-4 wd=0.01; full-FT/EncOnly/DecOnly lr=1e-5 wd=0.01; V1_p8 patience=8 (V1 model unchanged); strict metadata + trainable-key restore; no MoE collapse trigger; EOS sweep δ={0,3,4,5}.

## 0) Execution status

- units: total=10 complete=10 trained_diag_missing=0 pending=0

| fold | variant | status | best/final/loaded | params | val_ce | patient WER | control WER | peak MB | elapsed s | validated | cleanup | diag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fold_05 | B3_d1 | COMPLETE | 2928/4392/2928 | 241734144 | 0.3652 | 0.4322 | 0.0194 | 7287.0 | 2103.9 | True | True | True |
| fold_05 | FT_EncOnly | COMPLETE | 1464/2928/1464 | 88154112 | 0.9043 | 0.6473 | 0.0417 | 5275.2 | 1209.2 | True | True | True |
| fold_05 | FT_DecOnly | COMPLETE | 3294/4758/3294 | 153580032 | 0.3660 | 0.5174 | 0.0300 | 3978.1 | 1586.7 | True | True | True |
| fold_05 | V1_r32 | COMPLETE | 2196/3660/2196 | 12976128 | 0.4538 | 0.4690 | 0.0368 | 4640.0 | 2182.9 | True | True | True |
| fold_05 | V1_p8 | COMPLETE | 2928/5856/2928 | 3244032 | 0.4968 | 0.6289 | 0.0485 | 4446.5 | 3243.2 | True | True | True |
| fold_08 | B3_d1 | COMPLETE | 1464/2928/1464 | 241734144 | 0.3595 | 0.5039 | 0.0281 | 7287.7 | 1402.8 | True | True | True |
| fold_08 | FT_EncOnly | COMPLETE | 1830/3294/1830 | 88154112 | 0.9240 | 0.6473 | 0.0388 | 5275.2 | 1349.4 | True | True | True |
| fold_08 | FT_DecOnly | COMPLETE | 2562/4026/2562 | 153580032 | 0.3134 | 0.4961 | 0.0281 | 3978.1 | 1365.7 | True | True | True |
| fold_08 | V1_r32 | COMPLETE | 3660/5124/3660 | 12976128 | 0.5008 | 0.6405 | 0.0388 | 4640.0 | 2850.9 | True | True | True |
| fold_08 | V1_p8 | COMPLETE | 3660/6588/3660 | 3244032 | 0.5147 | 0.6037 | 0.0523 | 4446.5 | 3615.2 | True | True | True |

**Pending**: none — all 10 units completed, validated and diagnosed.

## 0. Metrics at δ=0.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_d1 | 0.4680 | 0.4031 | 0.4680 | 0.0237 | 0.0088 | 39.58/0.48/6.73 | 408.5/5/69.5 | 59.95 | 0.00 | 1.13 | 0.25 | 0.10 |
| FT_EncOnly | 0.6473 | 0.4515 | 0.6473 | 0.0402 | 0.0149 | 51.16/0.44/13.13 | 528/4.5/135.5 | 48.24 | 0.00 | 5.64 | 1.47 | 0.54 |
| FT_DecOnly | 0.5068 | 0.3945 | 0.5068 | 0.0291 | 0.0117 | 45.69/0.73/4.26 | 471.5/7.5/44 | 53.63 | 0.10 | 3.28 | 0.83 | 0.05 |
| V1_r32 | 0.5547 | 0.4054 | 0.5547 | 0.0378 | 0.0133 | 46.66/1.31/7.51 | 481.5/13.5/77.5 | 51.81 | 0.78 | 3.33 | 0.78 | 0.15 |
| V1_p8 | 0.6163 | 0.4243 | 0.6163 | 0.0504 | 0.0171 | 47.77/1.36/12.50 | 493/14/129 | 50.78 | 0.83 | 4.07 | 0.78 | 0.25 |

## 3. Metrics at δ=3.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_d1 | 0.4099 | 0.3529 | 0.4099 | 0.0237 | 0.0085 | 39.58/0.53/0.87 | 408.5/5.5/9 | 59.85 | 0.00 | 0.74 | 0.10 | 0.00 |
| FT_EncOnly | 0.5470 | 0.4039 | 0.5470 | 0.0407 | 0.0157 | 51.21/0.73/2.76 | 528.5/7.5/28.5 | 48.09 | 0.00 | 2.30 | 0.29 | 0.00 |
| FT_DecOnly | 0.4811 | 0.3927 | 0.4811 | 0.0296 | 0.0120 | 45.83/0.82/1.45 | 473/8.5/15 | 53.38 | 0.20 | 1.32 | 0.15 | 0.00 |
| V1_r32 | 0.5034 | 0.4033 | 0.5034 | 0.0368 | 0.0139 | 46.71/1.79/1.84 | 482/18.5/19 | 51.47 | 1.08 | 1.32 | 0.29 | 0.10 |
| V1_p8 | 0.5170 | 0.4044 | 0.5170 | 0.0494 | 0.0174 | 47.58/1.74/2.37 | 491/18/24.5 | 50.69 | 1.13 | 2.01 | 0.25 | 0.10 |

## 4. Metrics at δ=4.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_d1 | 0.4065 | 0.3525 | 0.4065 | 0.0237 | 0.0085 | 39.78/0.53/0.34 | 410.5/5.5/3.5 | 59.66 | 0.00 | 0.34 | 0.00 | 0.00 |
| FT_EncOnly | 0.5392 | 0.4056 | 0.5392 | 0.0417 | 0.0163 | 51.31/0.82/1.79 | 529.5/8.5/18.5 | 47.89 | 0.00 | 1.62 | 0.20 | 0.00 |
| FT_DecOnly | 0.4763 | 0.3927 | 0.4763 | 0.0291 | 0.0117 | 45.98/0.82/0.82 | 474.5/8.5/8.5 | 53.28 | 0.20 | 0.74 | 0.10 | 0.00 |
| V1_r32 | 0.4976 | 0.4083 | 0.4976 | 0.0373 | 0.0141 | 46.75/1.89/1.11 | 482.5/19.5/11.5 | 51.32 | 1.08 | 0.93 | 0.20 | 0.05 |
| V1_p8 | 0.5111 | 0.4107 | 0.5111 | 0.0489 | 0.0181 | 47.43/2.18/1.50 | 489.5/22.5/15.5 | 50.39 | 1.42 | 1.42 | 0.10 | 0.05 |

## 5. Metrics at δ=5.0 (2-fold equal means)

| variant | patient WER | patient CER | patient pooled WER | control WER | control CER | patient S/D/I pp | patient S/D/I counts | patient exact% | empty% | ins_any% | multi_ins% | repeat% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_d1 | 0.4079 | 0.3529 | 0.4079 | 0.0237 | 0.0085 | 39.97/0.58/0.24 | 412.5/6/2.5 | 59.41 | 0.00 | 0.25 | 0.00 | 0.00 |
| FT_EncOnly | 0.5378 | 0.4189 | 0.5378 | 0.0436 | 0.0170 | 51.55/0.87/1.36 | 532/9/14 | 47.60 | 0.00 | 1.27 | 0.10 | 0.00 |
| FT_DecOnly | 0.4748 | 0.3939 | 0.4748 | 0.0291 | 0.0119 | 46.17/0.87/0.44 | 476.5/9/4.5 | 53.04 | 0.20 | 0.34 | 0.10 | 0.00 |
| V1_r32 | 0.4966 | 0.4135 | 0.4966 | 0.0388 | 0.0148 | 47.09/1.89/0.68 | 486/19.5/7 | 51.03 | 1.08 | 0.59 | 0.10 | 0.05 |
| V1_p8 | 0.5078 | 0.4152 | 0.5078 | 0.0509 | 0.0202 | 47.43/2.47/0.87 | 489.5/25.5/9 | 50.15 | 1.62 | 0.83 | 0.05 | 0.00 |

## 4. EOS response curves & side effects (δ=0 -> δ=3/5)

| variant | patient WER δ0/δ3/δ4/δ5 | patient CER δ0/δ3/δ4/δ5 | control WER δ0/δ3/δ4/δ5 | δ3 gain pp | δ4 gain pp | δ5 gain pp | δ3 S/D/I Δpp | δ5 S/D/I Δpp | δ3 CER Δ | δ5 CER Δ | δ3 exact Δpp | δ5 exact Δpp | δ3 multi_ins Δpp | δ5 multi_ins Δpp | δ3 empty Δpp | δ5 empty Δpp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_d1 | — | 0.4031/0.3529/0.3525/0.3529 | 0.0237/0.0237/0.0237/0.0237 | 5.81 | 6.15 | 6.01 | +0.00/+0.05/-5.86 | +0.39/+0.10/-6.49 | -0.0502 | -0.0502 | -0.10 | -0.54 | -0.15 | -0.25 | +0.00 | +0.00 |
| FT_EncOnly | — | 0.4515/0.4039/0.4056/0.4189 | 0.0402/0.0407/0.0417/0.0436 | 10.03 | 10.80 | 10.95 | +0.05/+0.29/-10.37 | +0.39/+0.44/-11.77 | -0.0477 | -0.0326 | -0.15 | -0.64 | -1.18 | -1.37 | +0.00 | +0.00 |
| FT_DecOnly | — | 0.3945/0.3927/0.3927/0.3939 | 0.0291/0.0296/0.0291/0.0291 | 2.57 | 3.05 | 3.20 | +0.15/+0.10/-2.81 | +0.48/+0.15/-3.83 | -0.0018 | -0.0006 | -0.24 | -0.59 | -0.69 | -0.74 | +0.10 | +0.10 |
| V1_r32 | — | 0.4054/0.4033/0.4083/0.4135 | 0.0378/0.0368/0.0373/0.0388 | 5.14 | 5.72 | 5.81 | +0.05/+0.48/-5.67 | +0.44/+0.58/-6.83 | -0.0020 | +0.0081 | -0.34 | -0.78 | -0.49 | -0.69 | +0.29 | +0.29 |
| V1_p8 | — | 0.4243/0.4044/0.4107/0.4152 | 0.0504/0.0494/0.0489/0.0509 | 9.93 | 10.51 | 10.85 | -0.19/+0.39/-10.13 | -0.34/+1.11/-11.63 | -0.0199 | -0.0092 | -0.10 | -0.64 | -0.54 | -0.74 | +0.29 | +0.78 |

## 5. Strata summary (patient WER at δ=0 / δ=3)

| variant | Radio δ0/δ3 | UW δ0/δ3 | >=3.5s δ0/δ3 | mild δ0/δ3 | moderate δ0/δ3 | severe δ0/δ3 | profound δ0/δ3 | control δ0/δ3 |
|---|---|---|---|---|---|---|---|---|
| B3_d1 | 0.2824/0.2824 | 0.4289/0.4252 | 0.5862/0.4205 | 0.0485/0.0446 | 0.4167/0.2907 | 0.5911/0.5911 | 0.8159/0.7132 | 0.0237/0.0237 |
| FT_EncOnly | 0.5741/0.5231 | 0.8076/0.6838 | 0.7648/0.6031 | 0.1066/0.0969 | 0.4496/0.4360 | 0.8450/0.7965 | 1.1880/0.8585 | 0.0402/0.0407 |
| FT_DecOnly | 0.4398/0.4213 | 0.5674/0.5233 | 0.5269/0.5002 | 0.0756/0.0736 | 0.3256/0.3159 | 0.6667/0.6570 | 0.9593/0.8779 | 0.0291/0.0296 |
| V1_r32 | 0.7963/0.5278 | 0.6250/0.5833 | 0.6193/0.5494 | 0.0872/0.0775 | 0.5271/0.3895 | 0.7539/0.7403 | 0.8508/0.8062 | 0.0378/0.0368 |
| V1_p8 | 0.5278/0.4861 | 0.8627/0.6373 | 0.6910/0.5652 | 0.0969/0.0911 | 0.4147/0.3934 | 0.7926/0.7422 | 1.1609/0.8411 | 0.0504/0.0494 |

Anonymous per-speaker WER δ0/δ3 (all 10 units; full data in JSON `strata_delta0_delta3[*].per_speaker`):

| fold | spk_anon | severity | cohort | n | V1_p8 δ0/δ3 | B3_d1 δ0/δ3 | FT_EncOnly δ0/δ3 | FT_DecOnly δ0/δ3 | V1_r32 δ0/δ3 |
|---|---|---|---|---|---|---|---|---|---|
| fold_05 | SPK_008 | control | control | 510 | 0.0465/0.0446 | 0.0213/0.0213 | 0.0368/0.0368 | 0.0310/0.0310 | 0.0368/0.0349 |
| fold_05 | SPK_010 | control | control | 510 | 0.0504/0.0465 | 0.0174/0.0174 | 0.0465/0.0465 | 0.0291/0.0291 | 0.0368/0.0388 |
| fold_05 | SPK_013 | profound | dysarthric | 510 | 1.1609/0.8411 | 0.8159/0.7132 | 1.1880/0.8585 | 0.9593/0.8779 | 0.8508/0.8062 |
| fold_05 | SPK_019 | mild | dysarthric | 510 | 0.0969/0.0911 | 0.0485/0.0446 | 0.1066/0.0969 | 0.0756/0.0736 | 0.0872/0.0775 |
| fold_08 | SPK_007 | severe | dysarthric | 510 | 0.7926/0.7422 | 0.5911/0.5911 | 0.8450/0.7965 | 0.6667/0.6570 | 0.7539/0.7403 |
| fold_08 | SPK_011 | control | control | 510 | 0.0601/0.0601 | 0.0310/0.0310 | 0.0407/0.0426 | 0.0368/0.0368 | 0.0465/0.0446 |
| fold_08 | SPK_014 | control | control | 510 | 0.0446/0.0465 | 0.0252/0.0252 | 0.0368/0.0368 | 0.0194/0.0213 | 0.0310/0.0291 |
| fold_08 | SPK_023 | moderate | dysarthric | 510 | 0.4147/0.3934 | 0.4167/0.2907 | 0.4496/0.4360 | 0.3256/0.3159 | 0.5271/0.3895 |

## 6. Reference: prior 6-variant results at δ=0/3/4/5 (2-fold patient WER, from day report)

| variant | δ=0 | δ=3 | δ=5 |
|---|---|---|---|
| V1 | 0.6366 | 0.5300 | 0.5233 | 0.5208 |
| X1 | 0.5717 | 0.5111 | 0.5092 | 0.5092 |
| X1_F1 | 0.5567 | 0.5102 | 0.5063 | 0.5063 |
| X2_F1 | 0.5407 | 0.5092 | 0.5034 | 0.5029 |
| S8_C12 | 0.6047 | 0.5111 | 0.5039 | 0.5019 |
| S4_C8 | 0.5988 | 0.5271 | 0.5174 | 0.5179 |

## 7. Fold-direction conflicts among loc variants (patient WER ordering sign flips fold_05 vs fold_08)

- count: **9**

```json
[
  {
    "delta": 0.0,
    "pair": [
      "B3_d1",
      "FT_DecOnly"
    ],
    "fold_05_diff": -0.085271,
    "fold_08_diff": 0.007752
  },
  {
    "delta": 0.0,
    "pair": [
      "FT_DecOnly",
      "V1_r32"
    ],
    "fold_05_diff": 0.04845,
    "fold_08_diff": -0.14438
  },
  {
    "delta": 0.0,
    "pair": [
      "V1_r32",
      "V1_p8"
    ],
    "fold_05_diff": -0.159884,
    "fold_08_diff": 0.036822
  },
  {
    "delta": 3.0,
    "pair": [
      "FT_DecOnly",
      "V1_r32"
    ],
    "fold_05_diff": 0.033915,
    "fold_08_diff": -0.078488
  },
  {
    "delta": 3.0,
    "pair": [
      "FT_DecOnly",
      "V1_p8"
    ],
    "fold_05_diff": 0.00969,
    "fold_08_diff": -0.081395
  },
  {
    "delta": 4.0,
    "pair": [
      "FT_DecOnly",
      "V1_r32"
    ],
    "fold_05_diff": 0.024225,
    "fold_08_diff": -0.066861
  },
  {
    "delta": 4.0,
    "pair": [
      "FT_DecOnly",
      "V1_p8"
    ],
    "fold_05_diff": 0.006783,
    "fold_08_diff": -0.07655
  },
  {
    "delta": 5.0,
    "pair": [
      "FT_DecOnly",
      "V1_r32"
    ],
    "fold_05_diff": 0.017442,
    "fold_08_diff": -0.061047
  },
  {
    "delta": 5.0,
    "pair": [
      "FT_DecOnly",
      "V1_p8"
    ],
    "fold_05_diff": 0.005814,
    "fold_08_diff": -0.071706
  }
]
```

## 8. Notes

- All 10 units use the same deterministic per-epoch shuffle, whitelist pre-audio validation, strict metadata restore, FP32 eval/generate(64); V1_p8 differs from V1 only by patience 8 vs 4. Full-FT variants optimizer lr=1e-5 wd=0.01; FT_EncOnly strictly freezes decoder+proj_out (tied weight frozen); FT_DecOnly strictly freezes encoder and dedupes tied decoder embedding/proj_out weight; V1_r32 uses r=32 alpha=64 on the exact V1 target modules (12,976,128 params); all loc variants do not trigger MoE collapse detection.
- ckpt.pt optimizer state stripped after unit validation; best.pt retained for all units.
- No raw transcript/audio/real speaker IDs; anonymous SPK_xxx only; outer test/Block-2 never accessed.
