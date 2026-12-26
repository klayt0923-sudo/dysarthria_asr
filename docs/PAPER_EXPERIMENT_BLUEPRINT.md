# 构音障碍 ASR 论文实验、图表与中控总纲

> 版本：v1.0（固化稿，2026-12-26）
> 适用范围：EXP001 基线 / EXP003 v2 方法 / Table 2A 主流基座横向对比 / EOS 校准与病灶定位
> 红线：不触碰外层 outer test 与 Block-2；不修改历史受保护文件或已冻结变体；报告严禁原始转写文本、真实说话人 ID、音频或权重；所有提交前 `guard_commit.py` PASS。

## 1. 研究问题与核心口径

- 任务：UASpeech 构音障碍语音识别（16 kHz，M5 麦克风，单说话人短词/短句）。
- 核心评测：以说话人宏平均（macro-speaker）WER/CER 为主，同时报告 pooled WER/CER、错误类型 `S/D/I`（pp 与计数）、`exact%`、`empty%`、`ins_any%`、`multi_ins%`、`repeat_loop%`。
- 文本归一化：`dsr-norm-v1.1`（NFKC → lowercase → 非词字符转空格 → 折叠空白）；训练/验证/评测统一，不使用外挂语言模型或受限词表。
- 数据口径：EXP001 为 15 折 LOSO（全部 15 折）；EXP003 v2、EOS 诊断与 Table 2A 固定为 `fold_05` + `fold_08`，每折 11,695 train / 2,040 val，test=0、Block-2=0；所有数据访问前做 whitelist 白名单校验（`scripts/package_dataset_v2.py`，硬断言计数与折叠）。
- 随机性：全局 seed=42；per-epoch shuffle 固定公式；验证/生成纯 FP32；Whisper 生成 `max_new_tokens=64`，贪心解码；`val_ce` 选 `best.pt`（每 0.5 epoch 验证，patience=4，V1_p8 仅放宽至 8）。
- 硬件隔离：Kaggle-T4 结果必须显式打标 `hardware=Kaggle-T4, precision=fp16`，严禁与 r10 L40S `bf16` 混算均值；r10 仅使用 GPU1；不得执行关机/重启命令。

### 1.1 两套严格隔离的协议（Table 1/3 与 Table 2B）
- **全块 15-fold LOSO（Table 1 / Table 3）**：11,436 条全块话语，15 折逐患者留一（每折严格未见患者）；每折独立权重，用于 Table 1 基线（B0–B3）与 Table 3 方法对比；严禁与 Block-2 留出权重混用。
- **独立 Block-2 留出（Table 2B）**：仅使用 B1 + B3 训练，测试集为独立 Block-2；**绝不复用全块 15 折权重**；报告时严格区分 **CTEST 155 词**（uaspeech_canonical_155，文献对齐、与 PB-DSR 2024 CTEST 同口径）与 **TEST 255 词**（Block-2 其余提示词，单列泛化测试），两套词表不得混算。协议源文件：lock2_split.csv 与 lock2_ctest_pbdsr2024.csv；外层 test 永不访问。

### 1.2 统计与双口径规范
- Table 1 / Table 3 统一双口径与嵌套报告：δ=0（原始解码）、δ=3（统一 EOS 偏置）及嵌套 δ 最优值；不得只报告单一偏置。
- 显著性：15 名患者配对 **bootstrap 50,000 次重采样** + **Wilcoxon 符号秩检验** + **Holm–Bonferroni** 多重比较校正；仅有 15 名患者参与配对推断，对照 cohort 仅作安全侧描述。
- EOS 偏置必须同时报告 S/D/I、exact/empty/multi_ins 副作用与对照 WER，禁止把 EOS 侧效应当作方法收益。

## 2. 实验矩阵

### 2.1 EXP001 基线（r10 L40S bf16，15 折 LOSO）
- `B0`：Whisper-small.en zero-shot（冻结）；`B1`：Decoder-only 微调；`B2`：Encoder+Decoder 冻结基底上的适配器/部分微调；`B3`：全参微调（同口径上限）。
- 主要报告：Table 1 错误解剖（Patient/Control Macro WER & CER、S/D/I、exact/empty/multi-ins、Radio/UW、≥3.5s、严重度与匿名说话人）。
- Table 1 已固化的 15 折总体值：B0 1.466966 / B1 0.839932 / B2 0.570571 / B3 0.399997（patient macro WER；完整分项见 `experiments/exp_001_baseline/reports/`）。

### 2.2 EXP003 v2（r10 L40S bf16，fold_05 + fold_08，d1 协议）
- 冻结主系：`V0/V1/M1–M4`；探针：`P1/F1/F3/X1/X1_F1/X2_F1/X1_F3/S4_C8/S8_C12/S12_C4`。
- 定位手术探针（新增独立文件 `src/models/exp003_loc_probes.py`，不修改历史冻结变体）：
  - `B3_d1`：全参微调（Encoder + Decoder + 绑定词表头，去重绑定权重），lr=1e-5, wd=0.01；可训练 241,734,144。
  - `FT_EncOnly`：仅 Encoder 全参微调，Decoder + proj_out 严格冻结（绑定权重冻结），lr=1e-5, wd=0.01；可训练 88,154,112。
  - `FT_DecOnly`：仅 Decoder + proj_out 全参微调，Encoder 严格冻结，绑定权重按 `id(p)` 去重，lr=1e-5, wd=0.01；可训练 153,580,032。
  - `V1_r32`：V1 全部目标模块（Enc+Dec attn q/k/v/o + FFN fc1/fc2）LoRA r=32, alpha=64, dropout=0, lr=1e-4, wd=0.01；硬断言 12,976,128（=4×3,244,032）。
  - `V1_p8`：模型与 V1 完全相同（3,244,032），仅 `early_stopping_patience` 由 4 放宽至 8，max_epochs=10 不变。
- 运行顺序：fold_05/B3_d1 → fold_08/B3_d1 → fold_05/FT_EncOnly → fold_08/FT_EncOnly → fold_05/FT_DecOnly → fold_08/FT_DecOnly → fold_05/V1_r32 → fold_08/V1_r32 → fold_08/V1_p8 → fold_05/V1_p8；每单元验证后清理 `ckpt.pt` 优化器状态，保留 `best.pt`。
- 自动诊断：对 10 个 `best.pt` 统一跑 `scripts/diagnose_exp003_v2_checkpoints.py`，EOS 网格 δ∈{0.0, 3.0, 4.0, 5.0}；输出 `experiments/exp_003_v2/reports/localization_surgery.{json,md}`（仅脱敏聚合，含 δ 表、EOS 副作用、Radio/UW、≥3.5s、严重度、匿名 SPK_xxx、逐折值与 fold 方向冲突）。

### 2.3 EOS 公平校准（EXP001 B2/B3，15 折）
- 只读扫描 `<EXP001_FORMAL_SEED42_ROOT>/checkpoints/fold_00..fold_14/{B2,B3}/best.pt`；若完整保留则对 B2/B3 各 15 折 `best.pt` 使用纯 FP32 `generate(64)`、严格复用各折原验证 manifest（不触碰 Block-2），扫描 δ∈{0.0, 3.0, 4.0, 5.0}。
- 输出 `experiments/exp_001_baseline/reports/table1_eos_calibration.{json,md}`：15 折 Patient/Control Macro WER、CER、S/D/I、exact%、empty%、multi_ins% 及逐折值；若权重不全则只记录缺失清单并正常收尾。

### 2.4 Table 2A 主流基座横向对比（Kaggle T4 fp16；最终 6 基座）
- 隔离红线：仅新增独立代码 src/train/run_table2a_baselines.py 与 	ests/test_table2a_cpu.py；不修改 EXP003 D1 入口、受保护文件与已有模型文件。
- 数据：与 EXP003 完全同一 fold_05/fold_08 whitelist（11,695 train / 2,040 val）、同一归一化与 WER/CER 评分；报告显式 hardware=Kaggle-T4, precision=fp16，不与 r10 混算/混拼精度。
- **acct1（Whisper 3 尺幅，去掉 tiny 省 quota）**：openai/whisper-base.en（74M）、openai/whisper-small.en（244M）、openai/whisper-medium.en（769M）；每模型 old_05/08 × (Zero-shot + V1-LoRA)，条件允许加 Full-FT 探针。V1-LoRA = Enc+Dec 全部 attn q/k/v/o + FFN fc1/fc2，r=8 alpha=16 dropout=0，lr=1e-4 wd=0.01；medium 自动 gradient checkpointing + micro_batch=2 × grad_accum=8（有效 batch=16）；评估 δ∈{0.0, 3.0, 5.0}。
- **acct2（SSL-CTC 精确 3 基座）**：acebook/wav2vec2-base-960h（94.4M，复用已有英文 CTC 头，骨干 lr=1e-5/3e-5）、acebook/hubert-base-ls960（95M，新增字符 CTC 头 lr=1e-4 + 预热，骨干 lr=1e-5/3e-5）、microsoft/wavlm-base-plus（94.7M，同 HuBERT CTC 配方）；冻结 CNN feature_extractor，微调 Transformer 主干 + CTC 头；保留原生特征预处理（不额外 RMS 归一化）；动态 padding（非 30s Whisper pad）、AdamW + Cosine + 10% warmup、max_epochs=10、每 0.5 epoch 纯 CTC loss 选点（patience=4）、有效 batch=16（按显存调整 micro_batch × grad_accum）、纯 greedy CTC 解码（无外部 LM / 无受限词表）。
- **最强 SSL 3–5M PEFT 对照**：Table 2A 同时列出来自 Table 3 的最强 3–5M 参数 PEFT 内部锚点（X2_F1 3,282,432 参数：δ=0 0.540698 / δ=3 0.509205；S8_C12 3,391,488 参数：δ=5 0.501938），用于与 SSL-CTC 全参与 Whisper 梯队同口径参照，不改变其 r10 bf16 来源标注。
- 单元产物：每单元原子写入脱敏 JSON（amily/model_id/mode/hardware/precision/decoding_mode/total_params/trainable_params/trainable_pct/val_loss/Patient&Control WER(δ0,δ3,δ5)/CER/S/D/I/exact%/peak_vram_mb/elapsed_s/best_step）；单次 Kaggle kernel ≤9h，按模型/折拆分；本轮 T4 fp16 先完成 2 折同精度横评与配方验证，最终正式主表如需 L40S bf16 则全表统一精度重跑（不混拼精度）。
- 汇总：experiments/table_2a_backbones/reports/table2a_kaggle_2fold.{json,md}。

## 3. 图表与表格规划（论文）
- Table 1：EXP001 15 折基线 + 错误解剖（S/D/I、exact/empty/multi-ins、Radio/UW、时长与严重度分层）。
- Table 1-EOS：EXP001 B2/B3 的 δ 公平校准（与 B3 同口径对照）。
- Table 2A：Kaggle-T4 fp16 基座梯队（Whisper 四尺幅 × ZS/V1-LoRA；SSL+CTC 2–3 模型）。
- Table 3：EXP003 冻结主系（V1/M1–M4）+ 探针 + EOS 网格对比。
- Table 4：定位手术（B3_d1 / FT_EncOnly / FT_DecOnly / V1_r32 / V1_p8）2 折对比与冻结侧/可训练侧归因。
- Figures：EOS bias 响应曲线（Patient WER/CER vs δ，同时标出 S/D/I 副作用）；定位手术参数-效果对照（含 V1_r32 饱和性）；逐说话人/严重度森林与折叠方向冲突审计；错误类型堆叠图。

## 4. 决策规则与防线
- 任何模态/变体出现 MoE 路由塌缩触发（`collapse_flags` 非空）必须报告为 collapsed，不得进入主结论。
- 两折方向冲突（fold_05 与 fold_08 排序翻转）必须显式列出，不以单折均值掩盖。
- EOS 偏置必须同时检查患者 WER/CER、对照 WER、`S/D/I`、`exact/empty/multi_ins` 与 `multi_ins` 副作用，禁止只看单项 WER。
- 所有训练/评估保留严格 metadata（config SHA `1a09b5e4…`、base SHA `6014ac49…`、code SHA、seed=42、fold、variant），best.pt 与 d1_report 一致性校验通过方可进入报告。
- 数据/隐私：只允许脱敏聚合与匿名 `SPK_xxx`；`guard_commit.py` PASS 才可 commit/push；每次推送前 `git pull --rebase origin main`。

## 5. 当前进度快照（2026-12-26 夜）
- EXP001 15 折 B0–B3 已完成；B2/B3 各 15 折 `best.pt` 在盘，待 EOS 公平校准。
- EXP003 v2 冻结主系与探针已完成并入库报告；定位手术 10 单元已启动 r10 通宵队列（代码 commit 基线 6028459 → loc 代码提交后 HEAD 以 git 为准），队列完成后自动全量 δ∈{0,3,4,5} 诊断。
- Table 2A 独立运行器与 CPU 单测已提交；Kaggle 两账号 quota 刷新后额度 30h/账号；最终锁定 acct1 whisper-base.en / whisper-small.en / whisper-medium.en 与 acct2 wav2vec2-base-960h / hubert-base-ls960 / wavlm-base-plus 6 基座，新字符 CTC 头与参数组已支持；Table 2B 文献锚点见 docs/TABLE2B_LITERATURE_ANCHORS.md。
