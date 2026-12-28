# Table 2B independent Block-2 holdout (4 units, de-identified)


- train: dysarthric B1+B3 + control B1+B3 (D13+C13) or control B1+B2+B3 (D13+C123).

- test: patient Block-2 only; CTEST 155 vs TEST 255 reported separately.

- dual decoding: greedy open + prefix-tree closed; no Table 1 weights.

| combo | variant | TEST open Patient WER/CER | TEST closed Patient WER/CER | CTEST open Patient WER/CER | CTEST closed Patient WER/CER |
|---|---|---|---|---|---|
| D13+C13 | V1 | 0.479577/0.370268 | 0.398763/0.368253 | 0.298201/0.228750 | 0.278093/0.229764 |
| D13+C13 | W2 | 0.494112/0.492429 | 0.482941/0.508201 | 0.214822/0.183125 | 0.215238/0.193574 |
| D13+C123 | V1 | 0.430460/0.325140 | 0.352820/0.328626 | 0.267859/0.204313 | 0.241329/0.201569 |
| D13+C123 | W2 | 0.343437/0.321698 | 0.338504/0.329088 | 0.212191/0.178482 | 0.209199/0.183255 |
