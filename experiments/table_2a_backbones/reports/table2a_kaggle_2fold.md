# Table 2A — Kaggle T4 fp16 Backbone Baselines (2-fold, de-identified)

- hardware=**Kaggle-T4**, precision=**fp16** (never pooled with r10 L40S bf16)

- folds: fold_05 + fold_08; 11,695 train / 2,040 val; test=0, Block-2=0; same normalization and WER/CER scoring as EXP003; seed=42.

- units found: **16/18**; 2 pending units are cancelled: whisper-medium V1-LoRA (acct2, Kaggle 12h session limit; no unit JSON written).
- note: medium ZS 2 folds preserved from acct1 v1; no metrics imputed for cancelled LoRA.

## Main table (2-fold means)

| family | model_id | mode | params | trainable | % | val_loss | Patient WER δ0/δ3/δ5 | Control WER δ0/δ3/δ5 | Patient CER δ0/δ3/δ5 | Patient S/D/I δ0 pp | Patient exact% δ0 | empty% δ0 | multi_ins% δ0 | peak MB | elapsed s | best_step (f05/f08) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper | openai/whisper-base.en | zs | 72593408 | 0 | 0.000 | 7.7667 | 2.4414/1.2888/0.9399 | 0.3450/0.3362/0.3154 | 1.2954/0.6917/0.6271 | 73.64/0.39/170.11 | 24.71 | 0.00 | 19.17 | 650 | 359.9 | 0/0 |
| whisper | openai/whisper-base.en | lora | 73674752 | 1081344 | 1.468 | 0.5755 | 0.6657/0.6124/0.5974 | 0.0959/0.0969/0.1008 | 0.5220/0.4955/0.4972 | 57.03/0.78/8.77 | 42.21 | 0.10 | 1.57 | 1344 | 5649.3 | 4380/4380 |
| whisper | openai/whisper-small.en | zs | 241734144 | 0 | 0.000 | 7.3330 | 2.3236/1.4869/1.0233 | 0.2587/0.2553/0.2544 | 1.4634/0.8349/0.6478 | 67.93/0.24/164.20 | 29.80 | 0.00 | 19.12 | 1905 | 1288.0 | 0/0 |
| whisper | openai/whisper-small.en | lora | 244978176 | 3244032 | 1.324 | 0.5061 | 0.5741/0.5203/0.5078 | 0.0499/0.0494/0.0518 | 0.4159/0.4083/0.4185 | 47.82/1.26/8.33 | 50.74 | 0.74 | 0.83 | 4107 | 15005.1 | 2920/3650 |
| whisper | openai/whisper-medium.en | zs | 763856896 | 0 | 0.000 | 8.1284 | 2.3585/1.4574/1.1429 | 0.2117/0.2078/0.2059 | 1.3427/0.7878/0.6815 | 67.97/0.29/167.59 | 30.34 | 0.10 | 17.30 | 5334 | 4102.8 | 0/0 |
| ctc | facebook/wav2vec2-base-960h | ft | 94396320 | 90195872 | 95.550 | 0.9744 | 0.6662/—/— | 0.0610/—/— | 0.5009/—/— | 64.10/2.47/0.05 | 33.38 | 1.72 | 0.00 | 6256 | 3066.7 | 5840/3285 |
| ctc | facebook/hubert-base-ls960 | ft | 94396320 | 90195104 | 95.549 | 1.2342 | 0.7820/—/— | 0.2626/—/— | 0.5713/—/— | 70.54/7.66/0.00 | 21.81 | 6.81 | 0.00 | 6240 | 2563.5 | 4745/2190 |
| ctc | microsoft/wavlm-base-plus | ft | 94406544 | 90205328 | 95.550 | 1.2176 | 0.7679/—/— | 0.2829/—/— | 0.5510/—/— | 72.87/3.92/0.00 | 23.48 | 2.79 | 0.00 | 12470 | 3826.3 | 3650/2190 |

## Per-fold detail

| family | model_id | mode | fold | val_loss | Patient WER δ0/δ3/δ5 | Control WER δ0/δ3/δ5 | Patient CER δ0 | S/D/I pp δ0 | exact% δ0 | multi_ins% δ0 | best_step | final_step | head/lr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper | openai/whisper-base.en | zs | fold_05 | 7.7457 | 2.6618/1.0155/0.7849 | 0.3246/0.3169/0.3004 | 1.4027 | 73.64/0.39/170.11 | 24.71 | 19.17 | 0 | 0 | — — |
| whisper | openai/whisper-base.en | zs | fold_08 | 7.7877 | 2.2209/1.5620/1.0950 | 0.3653/0.3556/0.3304 | 1.1882 | 73.64/0.39/170.11 | 24.71 | 19.17 | 0 | 0 | — — |
| whisper | openai/whisper-base.en | lora | fold_05 | 0.5301 | 0.6066/0.5533/0.5320 | 0.0921/0.0911/0.0950 | 0.5235 | 57.03/0.78/8.77 | 42.21 | 1.57 | 4380 | 5840 | — — |
| whisper | openai/whisper-base.en | lora | fold_08 | 0.6208 | 0.7248/0.6715/0.6628 | 0.0998/0.1027/0.1066 | 0.5205 | 57.03/0.78/8.77 | 42.21 | 1.57 | 4380 | 5840 | — — |
| whisper | openai/whisper-small.en | zs | fold_05 | 7.3804 | 2.7432/1.3091/0.8643 | 0.2422/0.2374/0.2384 | 1.6293 | 67.93/0.24/164.20 | 29.80 | 19.12 | 0 | 0 | — — |
| whisper | openai/whisper-small.en | zs | fold_08 | 7.2856 | 1.9041/1.6647/1.1822 | 0.2752/0.2733/0.2703 | 1.2976 | 67.93/0.24/164.20 | 29.80 | 19.12 | 0 | 0 | — — |
| whisper | openai/whisper-small.en | lora | fold_05 | 0.4920 | 0.5426/0.4680/0.4554 | 0.0465/0.0446/0.0475 | 0.4182 | 47.82/1.26/8.33 | 50.74 | 0.83 | 2920 | 4380 | — — |
| whisper | openai/whisper-small.en | lora | fold_08 | 0.5203 | 0.6056/0.5727/0.5601 | 0.0533/0.0543/0.0562 | 0.4136 | 47.82/1.26/8.33 | 50.74 | 0.83 | 3650 | 5110 | — — |
| whisper | openai/whisper-medium.en | zs | fold_05 | 8.1619 | 2.8634/1.3333/0.9651 | 0.1948/0.1919/0.1899 | 1.4319 | 67.97/0.29/167.59 | 30.34 | 17.30 | 0 | 0 | — — |
| whisper | openai/whisper-medium.en | zs | fold_08 | 8.0949 | 1.8537/1.5814/1.3207 | 0.2287/0.2238/0.2219 | 1.2535 | 67.97/0.29/167.59 | 30.34 | 17.30 | 0 | 0 | — — |
| ctc | facebook/wav2vec2-base-960h | ft | fold_05 | 0.8673 | 0.5262/—/— | 0.0417/—/— | 0.4372 | 64.10/2.47/0.05 | 33.38 | 0.00 | 5840 | 7300 | pretrained_reused 3e-05/None |
| ctc | facebook/wav2vec2-base-960h | ft | fold_08 | 1.0815 | 0.8062/—/— | 0.0804/—/— | 0.5646 | 64.10/2.47/0.05 | 33.38 | 0.00 | 3285 | 4745 | pretrained_reused 3e-05/None |
| ctc | facebook/hubert-base-ls960 | ft | fold_05 | 1.0138 | 0.6289/—/— | 0.1221/—/— | 0.4609 | 70.54/7.66/0.00 | 21.81 | 0.00 | 4745 | 6205 | new_char_head 3e-05/0.0003 |
| ctc | facebook/hubert-base-ls960 | ft | fold_08 | 1.4547 | 0.9351/—/— | 0.4031/—/— | 0.6818 | 70.54/7.66/0.00 | 21.81 | 0.00 | 2190 | 3650 | new_char_head 3e-05/0.0003 |
| ctc | microsoft/wavlm-base-plus | ft | fold_05 | 0.9766 | 0.6492/—/— | 0.1754/—/— | 0.4753 | 72.87/3.92/0.00 | 23.48 | 0.00 | 3650 | 5110 | new_char_head 3e-05/0.0003 |
| ctc | microsoft/wavlm-base-plus | ft | fold_08 | 1.4586 | 0.8866/—/— | 0.3905/—/— | 0.6266 | 72.87/3.92/0.00 | 23.48 | 0.00 | 2190 | 3650 | new_char_head 3e-05/0.0003 |

## Reference: strongest 3–5M PEFT anchors (r10 L40S bf16, not pooled)

| variant | trainable params | patient WER δ0 | δ3 | δ5 | source |
|---|---|---|---|---|---|
| X2_F1 | 3,282,432 | 0.540698 | 0.509205 | — | r10 L40S bf16 |
| S8_C12 | 3,391,488 | — | — | 0.501938 | r10 L40S bf16 |

## Pending units

- acct1 whisper `openai/whisper-medium.en` lora fold_05
- acct1 whisper `openai/whisper-medium.en` lora fold_08

## Notes

- Kaggle account limit: max 2 concurrent GPU sessions/account; pending models are submitted automatically when a slot frees; per-unit outputs are written atomically.
- `wav2vec2-base-960h` reuses the pretrained English CTC head; `hubert-base-ls960` and `wavlm-base-plus` use a newly initialized 32-token character CTC head trained with lr=1e-4 and 10% warmup while the backbone uses lr=3e-5; CNN feature_extractor is frozen in all CTC runs; native features (no RMS normalization); greedy CTC, no external LM, no constrained lexicon.
- No raw transcripts, audio, or real speaker IDs; aggregates only.
