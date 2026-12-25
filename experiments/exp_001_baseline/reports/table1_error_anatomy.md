# EXP001 Table 1 — Error Anatomy (de-identified aggregate report)

Source: `predictions_seed42.jsonl.gz` (45,744 rows: B0/B1/B2/B3 x 11,436), manifest + progress_state. Only aggregate numbers, rates, counts and anonymous `SPK_xxx` ids are present; no raw text/audio/real ids.

Definitions: word errors from Levenshtein backtrace on normalized words (S/D/I); contributions S_pp/D_pp/I_pp = 100 * count / total ref words; `exact_match_acc` = fraction utts with 0 word edits; `ins_any_rate` = P(I>=1); `multi_ins_rate` = P(I>=2); `repeat_loop_rate` = P(same word repeated >=3 consecutively); `cls` mapping: digit=Digits, command_word=Computer Commands, letter=Radio, common_word=Common, uncommon_word=Uncommon (UW).

## 1) Overall S/D/I + multi-word hallucination (B0/B1/B2/B3)

| System | n_utt | ref_words | S | D | I | S pp | D pp | I pp | pooled WER | pooled CER | macro WER | macro CER | exact_acc | 1-exact | (1-exact)-WER pp | empty% | len1% | len2% | >=3% | >=5% | repeat3% | ins_any% | multi_ins% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 11436 | 11556 | 7645 | 30 | 9278 | 66.16 | 0.26 | 80.29 | 1.4670 | 0.9688 | 1.4670 | 0.9696 | 0.3275 | 0.6725 | -79.45 | 0.01 | 73.83 | 14.04 | 12.12 | 3.11 | 2.12 | 25.65 | 11.94 |
| B1 | 11436 | 11556 | 6473 | 51 | 3179 | 56.01 | 0.44 | 27.51 | 0.8397 | 0.5353 | 0.8399 | 0.5357 | 0.4313 | 0.5687 | -27.09 | 0.02 | 86.82 | 8.32 | 4.84 | 0.88 | 0.41 | 12.64 | 4.77 |
| B2 | 11436 | 11556 | 5812 | 87 | 687 | 50.29 | 0.75 | 5.95 | 0.5699 | 0.4235 | 0.5706 | 0.4241 | 0.4892 | 0.5108 | -5.92 | 0.22 | 95.79 | 3.38 | 0.60 | 0.11 | 0.06 | 3.50 | 0.59 |
| B3 | 11436 | 11556 | 4514 | 37 | 63 | 39.06 | 0.32 | 0.55 | 0.3993 | 0.3506 | 0.4000 | 0.3513 | 0.6050 | 0.3950 | -0.43 | 0.00 | 98.80 | 1.15 | 0.05 | 0.01 | 0.00 | 0.48 | 0.05 |

B2 minus B3 decomposition (pp): {"wer_pooled_gap_pp": 17.0647, "macro_speaker_wer_gap_pp": 17.0574, "S_gap_pp": 11.2322, "D_gap_pp": 0.4327, "I_gap_pp": 5.3998, "one_minus_exact_gap_pp": 11.5775, "ins_any_rate_gap_pp": 3.0168, "multi_ins_rate_gap_pp": 0.5421, "repeat_loop_gap_pp": 0.0612}

## 2a) Severity strata (all arms macro WER; B2/B3 detail)

| Severity | n_utt | B0 WER | B1 WER | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% | B2 S/D/I pp | B3 S/D/I pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mild | 3825 | 0.5004 | 0.1959 | 0.1710 | 0.0843 | 8.67 | 0.0871 | 0.0479 | 83.84 | 91.69 | 0.08 | 0.03 | 15.8/0.3/1.0 | 8.2/0.0/0.3 |
| moderate | 2280 | 1.4137 | 0.7442 | 0.5468 | 0.2512 | 29.57 | 0.3519 | 0.1872 | 54.74 | 75.04 | 0.75 | 0.04 | 44.4/0.7/9.7 | 24.7/0.1/0.3 |
| severe | 2295 | 1.8012 | 1.1445 | 0.7197 | 0.4739 | 24.58 | 0.5309 | 0.4067 | 37.04 | 52.98 | 0.74 | 0.00 | 62.1/1.0/8.8 | 46.5/0.5/0.4 |
| profound | 3036 | 2.4644 | 1.4884 | 0.9760 | 0.8507 | 12.52 | 0.8192 | 0.8119 | 9.55 | 15.97 | 1.02 | 0.13 | 89.2/1.2/7.2 | 83.2/0.7/1.2 |

## 2b) Anonymous patient ranking (B2 vs B3 WER, sorted by B2-B3)

| spk_anon | severity | n_utt | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER |
|---|---|---|---|---|---|---|---|
| SPK_023 | moderate | 765 | 0.6960 | 0.2730 | 42.30 | 0.3947 | 0.1862 |
| SPK_007 | severe | 765 | 0.8862 | 0.5821 | 30.40 | 0.6175 | 0.5488 |
| SPK_006 | moderate | 765 | 0.5382 | 0.2497 | 28.85 | 0.3741 | 0.2068 |
| SPK_022 | severe | 765 | 0.7309 | 0.4851 | 24.58 | 0.5636 | 0.3904 |
| SPK_013 | profound | 765 | 0.9172 | 0.7296 | 18.76 | 0.7680 | 0.7719 |
| SPK_026 | severe | 765 | 0.5420 | 0.3545 | 18.76 | 0.4115 | 0.2809 |
| SPK_012 | moderate | 750 | 0.4063 | 0.2309 | 17.55 | 0.2870 | 0.1687 |
| SPK_004 | mild | 765 | 0.2885 | 0.1151 | 17.34 | 0.1685 | 0.0745 |
| SPK_027 | profound | 741 | 0.9866 | 0.8545 | 13.22 | 0.8367 | 0.8243 |
| SPK_020 | profound | 765 | 0.9897 | 0.8590 | 13.07 | 0.8049 | 0.7704 |
| SPK_003 | mild | 765 | 0.1630 | 0.0750 | 8.80 | 0.0702 | 0.0405 |
| SPK_017 | mild | 765 | 0.1643 | 0.1035 | 6.08 | 0.0839 | 0.0551 |
| SPK_019 | mild | 765 | 0.1514 | 0.0931 | 5.82 | 0.0748 | 0.0537 |
| SPK_005 | mild | 765 | 0.0880 | 0.0349 | 5.30 | 0.0383 | 0.0158 |
| SPK_025 | profound | 765 | 1.0103 | 0.9599 | 5.05 | 0.8672 | 0.8809 |

## 3) Word-class strata (prompt_kind; WER = macro speaker WER)

| Class | n_utt | B0 WER | B1 WER | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% | B2 S/D/I pp | B3 S/D/I pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Digits | 450 | 0.8422 | 0.5844 | 0.4756 | 0.4244 | 5.11 | 0.3567 | 0.3450 | 53.11 | 57.56 | 0.00 | 0.00 | 46.7/0.2/0.7 | 42.4/0.0/0.0 |
| Computer Commands | 832 | 1.1812 | 0.7169 | 0.4671 | 0.3455 | 12.17 | 0.3622 | 0.3017 | 56.01 | 67.19 | 0.00 | 0.00 | 43.9/0.0/1.8 | 32.8/0.0/0.6 |
| Radio | 1170 | 1.3992 | 0.8387 | 0.6041 | 0.3152 | 28.89 | 0.4375 | 0.2955 | 49.06 | 68.89 | 0.60 | 0.09 | 49.0/1.5/10.0 | 30.0/1.1/0.5 |
| Common | 4495 | 1.0722 | 0.6526 | 0.4449 | 0.3823 | 6.26 | 0.3756 | 0.3572 | 56.73 | 61.96 | 0.07 | 0.00 | 43.0/0.0/1.4 | 38.0/0.0/0.2 |
| Uncommon (UW) | 4489 | 1.9866 | 1.0729 | 0.7140 | 0.4476 | 26.63 | 0.4548 | 0.3659 | 39.34 | 55.91 | 1.29 | 0.11 | 59.3/1.5/10.6 | 43.3/0.5/0.9 |

## 4) Audio duration buckets (B2 vs B3)

| Bucket | n_utt(B2/B3) | B2 WER | B3 WER | B2-B3 pp | B2 CER | B3 CER | B2 Ins share% | B3 Ins share% | B2 exact% | B3 exact% | B2 multi_ins% | B3 multi_ins% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <1.0s | 0/0 | 0.0000 | 0.0000 | 0.00 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1.0-2.0s | 1572/1572 | 0.3361 | 0.2714 | 6.47 | 0.3964 | 0.4229 | 3.02 | 0.93 | 67.37 | 73.09 | 0.00 | 0.00 |
| 2.0-3.5s | 6689/6689 | 0.4775 | 0.3361 | 14.14 | 0.4028 | 0.3263 | 7.25 | 1.23 | 55.72 | 66.68 | 0.28 | 0.04 |
| >=3.5s | 3175/3175 | 0.8785 | 0.5946 | 28.39 | 0.4520 | 0.3656 | 15.45 | 1.62 | 25.48 | 41.26 | 1.54 | 0.09 |

## 5a) B2 vs B3 per-utterance win/loss matrix

| Cell | count | rate |
|---|---|---|
| both_correct | 5226 | 0.4570 |
| B3_fixed | 1693 | 0.1480 |
| B3_broke | 369 | 0.0323 |
| both_wrong | 4148 | 0.3627 |

Both-wrong edit-distance comparison: {"n_both_wrong": 4148, "counts": {"equal_edits": 3867, "B3_smaller_edits": 250, "B3_larger_edits": 31}, "rates_within_both_wrong": {"equal_edits": 0.932257, "B3_smaller_edits": 0.06027, "B3_larger_edits": 0.007473}, "B3_smaller_edits_overall_rate": 0.021861}

## 5b) Convergence dynamics (15 folds per arm)

| Arm | folds | best_step median (min-max) | final_step median (min-max) | epochs median | evals_reached median | early_stopped folds | elapsed median min (min-max) | total h |
|---|---|---|---|---|---|---|---|---|
| B1 | 15 | 3682 (2367-4997) | 4734 (3419-5260) | 9.0 (6.5-10.0) | 18 (13-20) | 11 | 52.54 (36.29-75.65) | 13.20 |
| B2 | 15 | 6039 (4392-9333) | 8235 (6588-10980) | 7.5 (6.0-10.0) | 15 (12-20) | 13 | 71.89 (57.79-136.14) | 19.69 |
| B3 | 15 | 1647 (1098-2745) | 3843 (3294-4941) | 3.5 (3.0-4.5) | 7 (6-9) | 15 | 37.5 (29.57-53.1) | 9.69 |

