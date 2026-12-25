# EXP003 v2 Threeway (V1 / M2 / P1) — 6-Unit Final Results & Zero-Retrain Diagnosis

- De-identified aggregate report; code commit `94eed69`; data: 2 folds x 3 variants x 2040 val utts; FP32 inference, no retraining; EOS sweep delta in {0,0.5,1,1.5,2,3} added only to eos_token_id. Definitions: S/D/I word Levenshtein; pp = 100*count/ref_words; exact_acc = 0-edit rate; multi_ins% = P(I>=2); word classes: digit=Digits, command_word=Commands, letter=Radio, common_word=Common, uncommon_word=UW.

## 1) Final 6-unit table (from d1_report.json)

| fold | variant | best_step | final_step | val_ce | patient Macro WER | control Macro WER | mild/moderate | severe | profound | control sep | elapsed s | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fold_05 | V1 | 2928 | 4392 | 0.496042 | 0.636628 | 0.049419 | 0.1066 | — | 1.1667 | 0.0494 | 2669 | False |
| fold_05 | M2 | 2928 | 4392 | 0.498774 | 0.559109 | 0.048450 | 0.1143 | — | 1.0039 | 0.0485 | 2822 | False |
| fold_05 | P1 | 1464 | 2928 | 0.518081 | 0.639535 | 0.062016 | 0.1337 | — | 1.1453 | 0.0620 | 2736 | False |
| fold_08 | V1 | 1830 | 3294 | 0.555095 | 0.636628 | 0.064922 | 0.4729 | 0.8004 | — | 0.0649 | 2138 | False |
| fold_08 | M2 | 3660 | 5124 | 0.531310 | 0.619186 | 0.047481 | 0.4612 | 0.7771 | — | 0.0475 | 3227 | False |
| fold_08 | P1 | 3660 | 5124 | 0.502597 | 0.625000 | 0.045543 | 0.4864 | 0.7636 | — | 0.0455 | 4027 | False |

2-fold means (patient / control / val_ce): {"V1": {"val_ce_mean": 0.525568, "patient_macro_wer_mean": 0.636628, "control_macro_wer_mean": 0.05717, "elapsed_s_mean": 2403.5, "collapsed_any": false}, "M2": {"val_ce_mean": 0.515042, "patient_macro_wer_mean": 0.589147, "control_macro_wer_mean": 0.047966, "elapsed_s_mean": 3024.5, "collapsed_any": false}, "P1": {"val_ce_mean": 0.510339, "patient_macro_wer_mean": 0.632267, "control_macro_wer_mean": 0.05378, "elapsed_s_mean": 3381.5, "collapsed_any": false}}

P1 A/B/C/D interventions 2-fold means: {"A": {"val_ce_mean": 0.510339, "pat_mean": 0.632267, "ctl_mean": 0.05378}, "B": {"val_ce_mean": 0.5093, "pat_mean": 0.620155, "ctl_mean": 0.054264}, "C": {"val_ce_mean": 0.515155, "pat_mean": 0.621124, "ctl_mean": 0.059109}, "D": {"val_ce_mean": 0.510134, "pat_mean": 0.632267, "ctl_mean": 0.05378}}

## 2) Diagnosis core: S/D/I, exact, multi_ins, Radio / UW, >=3.5s (baseline delta=0)

| fold | variant | S/D/I counts | S/D/I pp | exact% | multi_ins% | Radio WER (S/I pp) | UW WER (S/I pp) | >=3.5s WER (S/I pp) |
|---|---|---|---|---|---|---|---|---|
| fold_05 | V1 | 486 / 25 / 197 | 23.55 / 1.21 / 9.54 | 75.29 | 0.34 | 0.2037 (19.0 / 0.0) | 0.5159 (26.6 / 22.9) | 0.5824 (73.9 / 38.7) |
| fold_05 | M2 | 463 / 44 / 120 | 22.43 / 2.13 / 5.81 | 75.39 | 0.54 | 0.2037 (18.1 / 0.0) | 0.3946 (24.0 / 12.3) | 0.4060 (67.9 / 22.4) |
| fold_05 | P1 | 503 / 19 / 202 | 24.37 / 0.92 / 9.79 | 74.66 | 0.88 | 0.2130 (19.9 / 0.9) | 0.4020 (28.3 / 9.9) | 0.4870 (72.6 / 39.5) |
| fold_08 | V1 | 633 / 11 / 80 | 30.67 / 0.53 / 3.88 | 68.92 | 0.54 | 0.4120 (34.7 / 5.6) | 0.4449 (37.0 / 6.4) | 0.5158 (70.4 / 11.7) |
| fold_08 | M2 | 606 / 9 / 73 | 29.36 / 0.44 / 3.54 | 70.34 | 0.20 | 0.3148 (25.9 / 4.6) | 0.4167 (35.0 / 5.8) | 0.3549 (65.9 / 10.5) |
| fold_08 | P1 | 585 / 13 / 94 | 28.34 / 0.63 / 4.55 | 71.08 | 0.54 | 0.4630 (26.9 / 17.6) | 0.3909 (33.2 / 4.8) | 0.4066 (63.9 / 16.3) |

2-fold mean by variant (patient/control WER, S/D/I pp, exact%, multi_ins%, Radio/UW/≥3.5s WER):

| variant | patient WER | control WER | S/D/I pp | exact% | multi_ins% | Radio WER | UW WER | >=3.5s WER |
|---|---|---|---|---|---|---|---|---|
| V1 | 0.6366 | 0.0572 | 27.11 / 0.87 / 6.71 | 72.11 | 0.44 | 0.3079 | 0.4804 | 0.5491 |
| M2 | 0.5891 | 0.0480 | 25.90 / 1.28 / 4.68 | 72.87 | 0.37 | 0.2593 | 0.4056 | 0.3805 |
| P1 | 0.6323 | 0.0538 | 26.36 / 0.78 / 7.17 | 72.87 | 0.71 | 0.3380 | 0.3964 | 0.4468 |

## 3) EOS logit-bias sweep — best point and gains per unit

| fold | variant | best delta | Δpatient gain pp | Δcontrol pp | Δexact pp | Δmulti_ins pp | patient WER curve (δ=0→3.0) |
|---|---|---|---|---|---|---|---|
| fold_05 | V1 | 3.0 | 16.28 | -0.29 | 0.05 | -0.10 | 0.6366 → 0.5562 → 0.5504 → 0.5436 → 0.4787 → 0.4738 |
| fold_05 | M2 | 3.0 | 8.62 | -0.29 | 0.00 | -0.39 | 0.5591 → 0.5136 → 0.4990 → 0.4864 → 0.4826 → 0.4729 |
| fold_05 | P1 | 3.0 | 16.09 | -0.19 | 0.05 | -0.69 | 0.6395 → 0.6143 → 0.5969 → 0.5320 → 0.4903 → 0.4787 |
| fold_08 | V1 | 3.0 | 5.04 | 0.00 | -0.15 | -0.49 | 0.6366 → 0.6289 → 0.6095 → 0.6047 → 0.5969 → 0.5862 |
| fold_08 | M2 | 3.0 | 3.78 | 0.10 | -0.29 | -0.20 | 0.6192 → 0.6124 → 0.5969 → 0.5950 → 0.5921 → 0.5814 |
| fold_08 | P1 | 3.0 | 6.01 | 0.00 | -0.25 | -0.39 | 0.6250 → 0.6153 → 0.6085 → 0.6056 → 0.5756 → 0.5649 |

2-fold means of EOS best gains (all best at delta=3.0, edge of grid): {"V1": {"eos_best_delta": [3.0], "eos_patient_gain_pp_mean": 10.65895, "eos_control_change_pp_mean": -0.14535, "eos_exact_change_pp_mean": -0.04905, "eos_multi_ins_change_pp_mean": -0.2941}, "M2": {"eos_best_delta": [3.0], "eos_patient_gain_pp_mean": 6.2016, "eos_control_change_pp_mean": -0.0969, "eos_exact_change_pp_mean": -0.14705, "eos_multi_ins_change_pp_mean": -0.2941}, "P1": {"eos_best_delta": [3.0], "eos_patient_gain_pp_mean": 11.04655, "eos_control_change_pp_mean": -0.0969, "eos_exact_change_pp_mean": -0.09805, "eos_multi_ins_change_pp_mean": -0.5392}}

## 4) P1 A/B/C/D interventions (patient / control / val_ce)

| fold | A | B | C | D |
|---|---|---|---|---|
| fold_05 | 0.6395 / 0.0620 / 0.5181 | 0.6124 / 0.0620 / 0.5174 | 0.5562 / 0.0659 / 0.5352 | 0.6405 / 0.0620 / 0.5179 |
| fold_08 | 0.6250 / 0.0455 / 0.5026 | 0.6279 / 0.0465 / 0.5012 | 0.6860 / 0.0523 / 0.4951 | 0.6240 / 0.0455 / 0.5023 |

2-fold means: {"A": {"val_ce_mean": 0.510339, "pat_mean": 0.632267, "ctl_mean": 0.05378}, "B": {"val_ce_mean": 0.5093, "pat_mean": 0.620155, "ctl_mean": 0.054264}, "C": {"val_ce_mean": 0.515155, "pat_mean": 0.621124, "ctl_mean": 0.059109}, "D": {"val_ce_mean": 0.510134, "pat_mean": 0.632267, "ctl_mean": 0.05378}}

