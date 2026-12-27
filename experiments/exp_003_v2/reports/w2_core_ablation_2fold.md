# EXP003 W2_core（纯 PiSSA+DoRA）2 折归因对照（脱敏）

- code commit `a99f80778b9fc355fe80e4ca0b1b8004d523cbfd`; W2_core trainable params **3,446,784**
- structure: only the 192 V1 Enc+Dec attn/FFN linears upgraded to patched PiSSA+DoRA (r=8, alpha=16, dropout=0, `pissa_res_sha256`); NO `proj_out` bypass, NO LayerNorm unfreeze, NO Conv2 bypass; full lr=1e-4, wd=0.01; patience=6.
- folds fold_05 + fold_08; seed 42; bf16 train, FP32 master/val; strict restore/metadata; de-identified aggregates only.

## W2_core training and per-fold δ=0

| fold | best_step / final | val_ce | Patient WER δ0 | Control WER δ0 | Patient CE | Control CE |
|---|---|---|---|---|---|---|
| fold_05 | 1464 / 3660 | 0.524744 | 0.486434 | 0.040698 | 1.015785 | 0.033703 |
| fold_08 | 2196 / 4392 | 0.554636 | 0.505814 | 0.031977 | 1.081698 | 0.027574 |

## W2_core raw EOS bias sweep（2 折均值，strict dysarthric/control）

| δ | Pat WER | Pat CER | S/D/I pp | exact% | empty% | multi_ins% | Radio | UW | ≥3.5s | Control WER |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.4961 | 0.4096 | 45.11/1.41/3.10 | 53.33 | 0.88 | 0.25 | 0.4444 | 0.5551 | 0.5567 | 0.0363 |
| 3.0 | 0.4806 | 0.3997 | 45.06/1.45/1.55 | 53.53 | 0.88 | 0.05 | 0.4259 | 0.5368 | 0.5147 | 0.0349 |
| 4.0 | 0.4758 | 0.3991 | 45.20/1.50/0.87 | 53.33 | 0.88 | 0.00 | — | — | — | 0.0349 |
| 5.0 | 0.4763 | 0.3984 | 45.49/1.60/0.53 | 52.94 | 0.88 | 0.00 | — | — | — | 0.0359 |

## Attribution comparison（2 折均值 Patient WER）

| variant | trainable | δ=0 Patient WER | δ=3 Patient WER |
|---|---|---|---|
| W1 | 4279680 | 0.5586 | 0.5233 |
| W2 | 4482432 | 0.4700 | 0.4370 |
| W2_core | 3446784 | 0.4961 | 0.4806 |
| V1_p8 | 3244032 | 0.6163 | 0.5170 |
| B3_d1 | 241734144 | 0.4680 | 0.4099 |

- W1/W2 values from `wallbreakers_2fold`; V1_p8/B3_d1 from `localization_surgery`; W2_core from its own 2-fold diagnostics. Strict patient cohort objects only.
