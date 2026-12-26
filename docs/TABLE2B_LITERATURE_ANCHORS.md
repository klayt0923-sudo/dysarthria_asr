# Table 2B — 独立 Block-2 留出协议与文献锚点

> 本文件只记录协议与文献/实验锚点，不包含任何原始转写文本、真实说话人 ID、音频或权重；所有数值均为脱敏聚合。

## 1. 协议定位（与 Table 1 / Table 3 严格区分）

| 项目 | Table 1 / Table 3：全块 15-fold LOSO | Table 2B：独立 Block-2 留出 |
|---|---|---|
| 数据 | 全块 15 折 LOSO（11,436 条；每折严格 unseen patient） | Block-2 留出：训练仅使用 B1 + B3，测试为独立 Block-2 |
| 训练权重 | 全块 15 折各自的权重，严禁跨协议复用 | 仅 B1+B3 训练的独立权重，**绝不复用全块 15 折权重** |
| 测试词表口径 | `uaspeech_full_449`（全词表） | 区分 **CTEST 155 词**（`uaspeech_canonical_155`，文献对齐）与 **TEST 255 词**（其余 Block-2 提示词，单列） |
| 测试 cohort | 15 名患者 + 对照（按 LOSO 折） | 独立 Block-2 患者/对照；CTEST 协议零 Control 混入测试（以 `block2_ctest_pbdsr2024.csv` 为准） |
| 指标 | Patient/Control Macro WER & CER、S/D/I、exact/empty/multi-ins | 同口径；CTEST / TEST 分别报告，不混算 |
| 统计 | 15 患者配对 bootstrap(50,000) + Wilcoxon + Holm | 与 Table 1 同统计规范（样本量不足时仅报告描述统计并明示） |

- 协议源文件：`experiments/exp_001_baseline/block2_split.csv`（自定义 B1B3→B2 common holdout）与 `experiments/exp_001_baseline/block2_ctest_pbdsr2024.csv`（PB-DSR 2024 CTEST 155 词协议）。
- 外层 test 永不访问；Block-2 仅作为独立留出协议，不与 EXP003/Table 3 的 fold_05/fold_08 切片混合，也不与 Table 2A 的 Kaggle 数据混合。

## 2. 文献锚点（路线对齐）

1. **UASpeech 语料与评测口径**：构音障碍语音识别基准（15 名构音障碍患者 + 对照、16 kHz、固定提示词表）；文献中以 155 词规范提示词集作为与 PB-DSR 2024 CTEST 对齐的评测子集，其余 Block-2 提示词（255 词）作为更难的泛化 TEST 集分列报告。本仓库的 `uaspeech_full_449` 与 `uaspeech_canonical_155` 两个 lexicon 严格禁止混用。
2. **Wang et al. 2024 路线**：自监督语音编码器（SSL）在 UASpeech 上的迁移与参数高效微调（PEFT）路线；与本项目 Table 2A 的 SSL-CTC 3 基座（wav2vec2-base-960h / hubert-base-ls960 / wavlm-base-plus）以及 3–5M 可训练参数 PEFT 对照直接对应。
3. **DyPCL 路线**：面向构音障碍语音的自监督/动态提示与对比学习路线；本项目的 Table 2B 留出协议与 Table 3 的 3–5M PEFT 探针（最强代表：`X2_F1` 3,282,432 参数，δ=0 患者 Macro WER 0.540698、δ=3 0.509205；`S8_C12` 3,391,488 参数，δ=5 0.501938）作为同口径内部锚点。
4. **统计规范**：15 患者配对 bootstrap 50,000 次重采样、Wilcoxon 符号秩检验、Holm–Bonferroni 多重比较校正；Table 1 / Table 3 同时报告 `δ=0`（原始解码）与 `δ=3`（统一 EOS 偏置）双口径及嵌套 `δ` 最优值，避免 EOS 偏置差异被误读为方法收益。

## 3. 与 Table 2A 的边界

- Table 2A（Kaggle T4 fp16）只做主流基座同硬件/同精度梯度对比，显式打标 `hardware=Kaggle-T4, precision=fp16`；正式主表如改用 L40S bf16 则全表统一精度重跑，**绝不混拼精度或硬件**。
- Table 2B 的独立 Block-2 留出仅复用 B1+B3 训练定义、文本归一化与评分函数；模型权重、折划分、val/test 清单均与 Table 1/3、Table 2A 物理隔离。

## 4. 来源归档说明

- 在本地工作区未发现名为 `UASpeech_Table2_EXP003_6028459.md` 的归档文件；本文件依据 `docs/PAPER_EXPERIMENT_BLUEPRINT.md`、`experiments/exp_001_baseline/EXP001_SPEC_v1.2.md` 及现有报告（`experiments/exp_003_v2/reports/exp003_day_20261226.{json,md}`）同步 Table 2B 文献锚点与协议边界。
