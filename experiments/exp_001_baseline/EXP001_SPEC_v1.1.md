# EXP001_SPEC v1.1 — 构音障碍孤立词语音识别基线（UASpeech LOSO）

> ## ⚠️ SUPERSEDED — 本文件是 v1.1，已被 v1.2 取代
>
> **唯一有效的规格书是 [`EXP001_SPEC_v1.2.md`](EXP001_SPEC_v1.2.md)。**
> 本文件仅作历史留痕保留。以下表述**不得再引用**：
>
> | v1.1（作废） | v1.2 的规定 |
> |---|---|
> | H1 隐含为「加入患者数据」的净效应 | H1 是**两种完整配置**的差异，含「验证集组成」因素；另设 `B2_ctrl_val_diag` 量化 |
> | 单一 closed-lexicon 词表 | **`lexicon_id` 双词表**（449 / 155）强制，严禁混用 |
> | 单一 `block2_split.csv` | 拆为协议 A（自定义）+ 协议 B（PB-DSR 2024 CTEST） |
> | Day-0 报告保留细粒度临床字段 | **公开版已脱敏**，完整版存档于仓库外 |
> | gzip 损坏仅跳过 | **fail-closed**：损坏或解压 > 64 MB 一律阻断 |
>
> 请勿据本文件设计或执行任何实验。

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 版本 | **v1.1（取代 v1.0）** |
| 状态 | **Gate A v1.1 冻结（纯 CPU）** — 未开卡、未 Smoke、未训练 |
| 作者（执行） | DSH |
| 设计 | Gemini |
| 独立审计 | GPT |
| 前置 | `exp_000_data_audit`（Day-0 数据审计，结论保留不改） |
| 本轮依据 | GPT Gate A 独立审计的 4 项 BLOCKER + 6 项修订 |

> **v1.0（`EXP001_SPEC.md`）已作废**，仅作历史留痕保留，文件头带有 `SUPERSEDED` 标记。
> 本文件是**唯一有效**的 EXP001 规格。任何与 v1.0 冲突的表述以本文件为准。

---

## 0. v1.0 → v1.1 变更日志

| # | 变更 | 出处 | 位置 |
|---|---|---|---|
| 1 | commit 门禁改为**扫描 Git Index Blob**（`git cat-file blob/size`），`abs-path` 由 warn 升级为 **error** | BLOCKER 1 | `scripts/guard_commit.py` |
| 2 | LOSO 验证集改为**严重程度分层**（每折 1 mild/moderate + 1 severe/profound + 2 control） | BLOCKER 2 | `src/eval/build_splits.py` |
| 3 | `block2_split.csv` 锁定 **155 个标准文献对齐提示词**，uncommon 单列为 OOV 诊断 | BLOCKER 3 | `build_splits.py` + `canonical_155_prompts.json` |
| 4 | `predictions_schema.json` 扩展为 **Open/Closed 双解码**、可脱离 Manifest 独立复算 | BLOCKER 4 | schema |
| 5 | **统一基线矩阵**：B1/B2 = LoRA，B3 = Full FT；通道增广移出本实验 | 修订 5 | 本文件 §3 |
| 6 | **取消主基线强制 RMS 归一化**，保持发布版原始响度 | 修订 6 | 本文件 §5 |
| 7 | 指标口径统一为 **Macro Speaker WER（主）/ Macro Speaker CER（次）**；Bootstrap 与置换检验作用于**同一 15 维配对差值向量**；删除 Bootstrap p 值 | 修订 7 | `src/eval/dsr_metrics.py` |
| 8 | 归一化器升级 **`dsr-norm-v1.1`**：连字符 → 空格 为正式规范；清除 v1.0 矛盾表述 | 修订 8 | `dsr_metrics.py` + 审计 JSON |
| 9 | 回填 **Whisper 权重指纹**并完成**离线加载验证** | 修订 9 | 本文件 §6 + `whisper_weight_verification.json` |
| 10 | **数据最小化**：逐话语清单出库、临床细粒度字段剔除 | 修订 10 | 本文件 §10 |

---

## 1. 假设（可证伪）

- **H1**：`B2`（12 患者 + 11 对照 LoRA）在主终点 **Macro Speaker WER** 上优于 `B1`（Control-only LoRA），且配对差值 95% CI 不跨 0。
- **H2**：`B3`（同数据的全参数微调）在主终点上优于 `B2`（LoRA），且配对差值 95% CI 不跨 0。
- **H0**：上述差值 CI 均跨 0。

**证伪判据**：任一假设的配对差值 95% CI 跨 0 → 该假设判定不成立，按负结果入库。

---

## 2. 数据与切分协议（冻结）

### 2.1 语料事实

| 项 | 值 |
|---|---|
| 语料 | UASpeech（英文孤立词，脑瘫构音障碍 + 对照） |
| 说话人 | 28（**13 control + 15 dysarthric**） |
| 话语总数 | 21,382 |
| **严格 M5 可评话语** | **21,381**（剔除 1 条，见 §2.5） |
| 音频 | 16 kHz / 单声道 / PCM_16 |
| 通道 | M2–M8；**评测固定 M5** |

### 2.2 LOSO 折结构（每折固定）

| 角色 | Dysarthric | Control | 说明 |
|---|---|---|---|
| **test（外层测试）** | **1** | 0 | 被留出的患者，`B0–B4` 完全一致 |
| **val（验证 / 早停）** | **2** | **2** | **必须是 1 mild/moderate + 1 severe/profound**，再加 2 位对照 |
| **train（实际训练）** | **12** | **11** | **23 位说话人** |

> ⚠️ **表述红线**：`B2 / B3` 每折实际训练集恒为 **12 位 Dysarthric + 11 位 Control**。
> **严禁**表述为「14 患者 + 13 对照全部参与训练」——1 位测试患者与 2 位验证患者不参与训练，2 位验证对照不参与训练。

### 2.3 严重程度分层（v1.1 修复）

15 位患者按清晰度分为两组，**每折验证集从两组各取 1 人**：

| 组 | 人数 | 构成 |
|---|---|---|
| `mild_moderate` | **8** | 5 mild + 3 moderate |
| `severe_profound` | **7** | 3 severe + 4 profound |

v1.0 的缺陷：整池随机轮换导致 `fold_10` 两名验证患者均为 profound、`fold_12` 均为 mild，
使早停准则随折漂移。v1.1 用「最少被选次数优先 + 种子轮换」的贪心平衡分配，
实测验证集出现次数：

| 组 | 出现次数范围 | 说明 |
|---|---|---|
| mild_moderate | 1 – 2 | 15 个名额 / 8 人 |
| severe_profound | 2 – 3 | 15 个名额 / 7 人 |
| control | 2 – 3 | 30 个名额 / 13 人 |

每组内 `max − min ≤ 1`，并作为硬断言（`split_validation.json` 的 `val_balance_*`）。

### 2.4 切分生成与校验

- 产物：`loso_15fold.csv`（15 折 × 28 说话人 = **420 行**），含 `role`、`b1_role`、`val_severity_group`。
- 种子：`SPLIT_SEED = 20261210`；患者 / 对照**分别**做分层置换后环形轮换。
- 每位患者恰好当一次测试说话人；任一说话人永不跨折。
- **校验：110 项全部通过**，其中 15 条为 `fold_XX_val_stratified`（每折强制 1+1）。

### 2.5 严格 M5 与零回退

- 评测通道固定 **M5**；缺 M5 的话语**整条剔除**，绝不回退到 M7/M8。
- 实际剔除 **1 条**：`utt_id = SPK_012_B2_C13`（`mics = "7 8"`）。
- 21,382 → **21,381** 可评话语。

### 2.6 文献对齐的 canonical 155（v1.1 新增）

- 定义：每位说话人在**每个 block** 都朗读的 **155** 个提示词 =
  100 common words + 10 digits + 26 letters + 19 command words。
- 白名单：`canonical_155_prompts.json`（含 `prompt_id` 全清单与分类）。
- 话语量：canonical **12,993**（严格 M5 **12,992**）；uncommon **8,389**；合计 21,382。
- `block2_split.csv`（84 行）把两者**显式分开**：

| 列 | 含义 |
|---|---|
| `n_utts_canonical_155` | 该 (说话人, block) 的 canonical 话语数 |
| `n_utts_uncommon_oov_diag` | uncommon 话语数 |
| `n_utts_*_eval_mic5` | 同上，但已按严格 M5 过滤 |

- **主文献对齐口径**（`B1+B3` 训练 / `B2` 测试）**只用 canonical 155**；
  uncommon 单独作为 `uncommon_oov_diag` 诊断子集，绝不混入主对照。
- 实测：B2 测试集 canonical 每人 **155**（1 位说话人因缺 4 个提示词为 **151**）。

---

## 3. 基线矩阵（v1.1 统一，唯一有效版本）

| 系统 | 训练方式 | 训练数据 | 早停 / 选点数据 | 角色 |
|---|---|---|---|---|
| **B0** | 无（零样本） | — | — | 下界参考 |
| **B1** | **Whisper LoRA** | **仅 11 位对照** | **仅 2 位对照** | 干净语音参照 / 域偏移探针 |
| **B2** | **Whisper LoRA** | **12 患者 + 11 对照** | 2 患者 + 2 对照 | 主基线 |
| **B3** | **Whisper 全参数微调** | 同 B2（完全相同划分） | 同 B2 | 主方法对照 |
| *B4（可选）* | 冻结 WavLM/HuBERT + CTC | 同 B2 | 同 B2 | 可选补充，不阻塞主线 |

**关键约束**

1. `B1` 与 `B2` 的 **LoRA rank / alpha / target modules 完全相同**，否则 B1→B2 的差值不再是「加了患者数据」的净效应。
2. `B2` 与 `B3` **数据划分与外层测试集完全一致**，唯一差异是适配方式（LoRA vs 全参）。
3. **通道增广已从 EXP001 移除**，整体移交 `EXP002`（v1.0 中 B3 = 混合 + 通道增广的设定**作废**）。

**LoRA 超参（B1 与 B2 共用，冻结）**

| 项 | 值 |
|---|---|
| `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | `["q_proj", "v_proj"]`（编码器与解码器注意力） |
| `bias` | `none` |

### 3.1 `B1` Control-only 隔离红线

1. `B1` 训练只允许 11 位训练对照；
2. `B1` 早停与 checkpoint 选择只允许看 2 位验证对照；
3. 该折 2 位验证患者仅作独立诊断日志（`b1_role = b1_diagnostic_only`），**严禁参与 B1 的任何模型选择**；
4. 违反任一条，`B1` 即退回「已见病理数据」的模型，其与 `B2` 的差值不再可解释为域偏移效应。

---

## 4. 文本归一化 `dsr-norm-v1.1`

### 4.1 审计结论（`normalizer_collision_audit.json`，449 标签全覆盖）

| 归一化器 | 空串 | 碰撞组 | 涉及标签 | 唯一输出 |
|---|---|---|---|---|
| Whisper `EnglishTextNormalizer`（20250625） | 0 | **1** | **2** | 448 / 449 |
| **`dsr-norm-v1.1`** | **0** | **0** | 0 | **449 / 449** |

**Whisper 的致命碰撞**：

```
"0"  ←  {"Zero" (D0, digit),  "oh" (CW99, common_word)}
```

数字词展开把 `Zero` 变 `0`，同时把 `oh` 也当作 0 → 模型输出 `"0"` 时两个词同时算对，CER 被系统性低估。

### 4.2 规范（v1.1）

```
Unicode NFKC → 英文小写 → 标点（含连字符）转空格 → 空白规范化
```

- **连字符 → 空格是本版正式规范**：`X-ray` → `x ray`。这样模型输出 `"x ray"` 不会因为少了连字符被误罚。
  相关标签共 **6** 个，全部如实记录在审计 JSON 的 `checks.by_sublist.hyphenated`：

| 原始标签 | `dsr-norm-v1.1` | Whisper |
|---|---|---|
| `X-ray` | `x ray` | `x ray` |
| `able-bodied` | `able bodied` | `able bodied` |
| `ha-ha` | `ha ha` | `ha ha` |
| `re-united` | `re united` | `re united` |
| `roly-poly` | `roly poly` | `roly poly` |
| `thirty-five` | `thirty five` | **`35`**（数字展开，与 dsr 不同） |

- **保留**独立语义词 `a / an / the`、数字词、缩写、单字母标签；**不**做数字展开、**不**做英美拼写替换。
- **`ref_text` 与 `hyp_text` 调用完全同一个函数**（`predictions_schema.json` 中 `normalizer` 被 `const` 锁定为 `dsr-norm-v1.1`）。
- v1.0 中「`X-ray` 不被拆词」的表述**已删除**（与代码矛盾）。

---

## 5. 音频预处理（v1.1：取消 RMS 归一化）

| 项 | 规定 |
|---|---|
| 重采样 | 无（原生 16 kHz） |
| **响度归一化** | **不做**。主基线保持**发布版原始响度**：既不做逐话语 RMS 归一化，也不做额外峰值归一化。 |
| RMS 统计 | **仅记录**，不用于归一化 |
| 峰值归一化 | 不做（该发布版本身已峰值归一化，再归一无效） |
| 增广 | **初始基线零增广**；禁止 Speed Perturbation / Pitch Shift / Time Stretch / Formant Shift |
| 通道增广 | **移交 EXP002**，EXP001 不使用 |
| 定长处理 | 30 s 定长（超长裁切、过短补零），Whisper 标准 80 维 log-mel |

> **理由**：RMS 归一化本身是一个会改变 CER 的干预。把它放进主基线会让「方法改进」与「响度对齐」
> 无法区分。因此主基线保持原始响度，RMS 归一化单列为一个独立的后续消融实验。

---

## 6. 基座、解码与权重指纹

### 6.1 环境版本（实测，`whisper_weight_verification.json`）

| 组件 | 版本 |
|---|---|
| Python | 3.9.25 |
| PyTorch | **2.8.0** |
| Transformers | **4.57.6** |
| huggingface_hub | 0.36.2 |
| tokenizers | 0.22.2 |
| safetensors | 0.7.0 |
| **peft** | **MISSING（Gate B 阻断项，见 §11）** |

Gate A 全程 `CUDA_VISIBLE_DEVICES=""`；torch 仅被导入以读取版本与加载权重，**未执行任何 GPU 运算、未做前向推理**。

### 6.2 权重指纹（已离线验签）

| 项 | 值 |
|---|---|
| `model_id` | `openai/whisper-small.en` |
| **revision** | **`e8727524f962ee844a7319d92be39ac1bd25655a`** |
| **`model.safetensors` SHA256** | **`6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066`** |
| `model.safetensors` 字节数 | 966,992,008 |
| `config.json` SHA256 | `3441094addfb2a31ef62ea117e95bd6e437bbad8e93d3697fe420a4a6d3603a5` |
| `tokenizer.json` SHA256 | `5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0` |
| `vocab.json` SHA256 | `3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7` |
| `merges.txt` SHA256 | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| 参数量 | 241,734,144（241.7 M），fp32 |
| 结构 | d_model 768 / 12 encoder / 12 decoder / 80 mel / vocab 51864 / 1500 positions |
| 离线加载 | `WhisperProcessor` + `WhisperForConditionalGeneration`，`local_files_only=True`，device=**cpu**，**9/9 校验通过** |
| `sha256sum -c` | PASS（11 个文件全部匹配） |

其余 6 个文件的 SHA256 见 `whisper_weight_verification.json`。
**任何入库文件都不含绝对路径**（门禁把 `abs-path` 作为 hard error 拦截）。

### 6.3 解码配置（固定，禁止逐折调参）

| 参数 | 值 |
|---|---|
| `do_sample` | `False` |
| `num_beams` | **1（greedy）** |
| `max_new_tokens` | 64 |
| `language` / `task` | `en` / `transcribe` |
| `condition_on_prev_tokens` | `False` |
| `suppress_tokens` | Whisper 默认表 |
| **Open 解码** | `decoder_id = greedy_open_v1` → `hyp_text` |
| **Closed 解码** | `decoder_id_closed = prefix_tree_closed_v1` → `hyp_text_closed`（约束到 canonical-155 词典的前缀树） |

---

## 7. 指标定义（v1.1 统一）

| 优先级 | 指标 | 定义 |
|---|---|---|
| **Primary** | **Macro Speaker WER** | 先算每位测试患者的总词错误率，再对 **15 位患者取算术均值** |
| **Secondary** | **Macro Speaker CER** | 先算每位测试患者的总字错误率，再对 15 位患者取算术均值 |
| **Diagnostic** | **Closed-Lexicon Word Accuracy** | 基于 `hyp_text_closed` 的精确匹配率 |
| **文献对齐附加项** | **Pooled Corpus WER / CER** | `Σerrors / Σrefs`，**单独报告，绝不替代 Macro 主终点** |

- 空参考（`n_ref_chars = 0`）的话语**不计入分母，也不记 0 分**（有单测）。
- 跨折：15 折宏平均（每折等权），同时报告逐折值。
- 跨种子：mean ± std，禁止只报最优种子。
- **Macro 与 Pooled 不可互换**：单测用 3 说话人样例证明两者差 0.08（0.1333 vs 0.0533）。

---

## 8. 统计口径（v1.1 修复估计量不一致）

### 8.1 同一个 15 维向量

Bootstrap 与置换检验现在都作用于**同一个** `{speaker: 配对差值}` 映射，
其均值就是 Macro 端点的主估计量。v1.0 的缺陷是「Bootstrap 内部算 pooled CER、置换检验算 speaker 均值」——
两者描述的不是同一个量。v1.1 用单测硬断言：

```
point estimate == macro(A) - macro(B) == mean(paired diffs) == bootstrap observed == permutation observed
```

### 8.2 主报告：配对 Speaker Bootstrap 区间

| 项 | 值 |
|---|---|
| 重采样单元 | 说话人（有放回） |
| 次数 `B` | 10,000 |
| 种子 | 2,000 |
| 区间 | 95% percentile CI |
| **p 值** | **不输出**（`p_value: null`） |

**理由**：percentile bootstrap 给的是区间，不是检验。把它当 p 值是统计误用。

### 8.3 显著性：精确配对符号翻转置换检验

- 穷举 `2**15 = 32,768` 种患者级符号翻转，`p = #{s: |mean(s_i d_i)| ≥ |mean(d_i)|} / 2^N`。
- 已知基准（单测断言）：全零差值 → `1.0`；15 位同号非零 → `2/32768 = 0.00006103515625`。
- **独立成栏**，与 §8.2 的 CI 并列，不合并成单一结论。

### 8.4 可选的单向 bootstrap p（默认不报）

`directional_one_sided_bootstrap_p()` 仍然存在，但：
- 明确标注 `directional_one_sided_bootstrap_p`；
- 使用 plus-one `p = (k+1)/(B+1)`；`k=0, B=10000` 记为 **`0.0000999900`**（`1/10001`），**绝不写 `p < 0.0001`**；
- 不是双侧检验的替代品。

---

## 9. 产物与复算契约

```
experiments/exp_001_baseline/<fold|summary>/
  predictions.jsonl.gz   # LOCAL ONLY —— 绝不入库
  metrics.json
  receipt.md
  run.sh
```

`predictions_schema.json`（v1.1）保证单条记录**脱离外部 Manifest** 即可复算全部指标与分桶，
因为记录自带 `cohort / severity_band / block / prompt_id / prompt_kind / word_length_chars`，
并同时携带 **Open**（`hyp_text`）与 **Closed**（`hyp_text_closed`）两路解码结果。

**存储策略**：`predictions*.jsonl.gz` 含每条话语的原始假设（即模型对患者语音的输出），
**只存本地**，已由 `.gitignore` 与 `scripts/guard_commit.py` 双重拦截。

---

## 10. 隐私与数据最小化（v1.1）

### 10.1 出库的内容

| 文件 | 处置 |
|---|---|
| `dsr_manifest.csv.gz`（逐话语 + 每文件 SHA256 + 细粒度临床字段） | **移出 Git 索引**（`git rm --cached`），保留本地，加入 `.gitignore` |
| `predictions*.jsonl.gz` | `.gitignore` 拦截 |
| `dsr_file_manifest.csv.gz` | 本地 only（Day-0 起即如此） |

### 10.2 入库内容的最小化

`dsr_speaker_summary.csv` 与 `loso_15fold.csv` 现仅保留：
`spk_anon`、粗粒度 `cohort`、粗粒度 `severity_band`、折分配 / 角色、话语计数、声学中位数。
**已剔除** `diagnosis`（病因）、`motor_control`（运动控制描述）、`intelligibility_pct`（精确清晰度分值）。

### 10.3 UASpeech 授权边界声明

UASpeech 的参与者授权仅允许**学术 / 政府研究**使用，且**不授予再分发原始录音的权利**。
因此本仓库：
- 不含任何音频、特征缓存、模型权重、逐话语清单或预测明细；
- 只发布聚合统计与协议，使第三方可用其**自有授权副本**复算。

### 10.4 历史留痕的透明说明

- commit `8cf19cb` 与 `00004896` 的历史中**曾包含** `dsr_manifest.csv.gz`。
  该文件内容为**加盐匿名**的说话人 ID + 逐话语元数据 + 音频文件哈希，**不含音频、不含真实身份**，
  但含 `intelligibility_pct` 与 `diagnosis` 等细粒度临床字段。
- 本版已在 HEAD 上移除该文件；**未重写历史**。
- 若审计方要求彻底清除历史痕迹，需要一次破坏性的历史重写（`git filter-repo` + force push），
  这会让所有既有 commit hash 失效，属于需要单独授权的运维动作。

### 10.5 已知残留（需审计方裁决）

按本轮指令，Day-0 的两份产物**保留未改**，但它们仍含细粒度临床字段：

- `experiments/exp_000_data_audit/DATA_AUDIT_REPORT.md` §2.2（by_diagnosis）、§2.3（逐说话人 diagnosis / 清晰度%）
- `experiments/exp_000_data_audit/dsr_data_audit.json` 的 `2_speakers.per_speaker`

即：CSV 里已剔除的字段，在这两份文件里仍在。本轮按「禁止覆盖历史 Day-0」未作改动，
**请 GPT 明确是否需要同步脱敏**；如需，可在下一轮以「追加脱敏副本 + 原文件标注」的方式处理，而非原地覆盖。

---

## 11. Gate B 必检项（GPU Smoke 前置）

| # | 检查 | 判据 |
|---|---|---|
| **B-1** | **peft 可用** | 当前 `dapt` 环境 **peft = MISSING**；B1/B2 依赖 LoRA，必须在训练环境中安装并记录版本 |
| **B-2** | **LoRA 零初始化等价性** | 适配器 B 初始化为 0 时，step 0 的 logits 必须与基座**逐元素一致**（max abs diff < 1e-5） |
| **B-3** | **冻结参数梯度严格为零** | 所有 `requires_grad=False` 的参数 `.grad` 为 `None` 或全零（不得只是「很小」） |
| **B-4** | **Closed-Lexicon 真实约束解码** | `hyp_text_closed` 100% 落在 canonical-155 词典内；约束失败必须显式报错而非静默回退到 open 解码 |
| **B-5** | **权重离线加载** | ✅ 已在 Gate A 完成（9/9） |
| **B-6** | **单折 Smoke 复算闭环** | `predictions.jsonl.gz` 能被独立脚本重算出与 `metrics.json` 完全一致的 Macro WER/CER |

> Gate B **不得**在 `peft` 未安装的情况下宣称 B1/B2 完成；否则 LoRA 相关结论无意义。

---

## 12. Gate A v1.1 验收清单

| # | 产物 | 状态 |
|---|---|---|
| 1 | `scripts/guard_commit.py`（index blob + abs-path error） | ✅ 自测 17/17 |
| 2 | `loso_15fold.csv`（严重程度分层 + `b1_role`） | ✅ 110/110 校验 |
| 3 | `canonical_155_prompts.json` + `block2_split.csv` | ✅ 155 提示词，B2 每人 155（1 人 151） |
| 4 | `predictions_schema.json`（Open/Closed 双解码） | ✅ 含 9 项负例单测 |
| 5 | `EXP001_SPEC_v1.1.md`（本文件） | ✅ |
| 6 | `split_validation.json` | ✅ 110/110 |
| 7 | `normalizer_collision_audit.json` | ✅ `dsr-norm-v1.1` 0 空串 / 0 碰撞 |
| 8 | `metric_unit_tests.json` | ✅ 48/48 |
| 9 | `bootstrap_unit_tests.json` | ✅ 27/27（含估计量一致性断言） |
| 10 | `whisper_weight_verification.json` | ✅ 9/9 |
| 11 | `guard_commit_test_report.md` | ✅ 17/17 |

---

## 13. 风险与 Open Items

1. **peft 缺失** — 最高优先级，Gate B-1 未过则 LoRA 结论无效。
2. **重度层仅 3 位说话人** — 分层结论必须带 CI，不作点估计判断。
3. **5 位说话人通道不全**（最差人均 3.67 路）— 本实验只用 M5，影响有限；EXP002 通道增广需按下标对齐。
4. **221 条话语 > 10 s** — 统一按 30 s 载入（Whisper 定长），不额外裁尾，规则固定。
5. **Day-0 残留临床字段** — 见 §10.5，待裁决。
6. **历史 commit 含逐话语清单** — 见 §10.4，如需彻底清除需单独授权。

---

## 14. 预登记声明

- [x] 本规格书在**看到任何实验结果之前**完成。
- [x] 主终点（Macro Speaker WER）、聚合方式、统计口径、失败判据均已写死。
- [x] 未读取外层测试折任何信息。
- [x] 切分已冻结，`B0–B4` 外层测试集完全一致。
- [x] 归一化器已审计并锁定（`0 空串 / 0 碰撞`）。
- [x] 基座权重已离线验签并记录指纹。
- [ ] **Gate B 前置**：安装 `peft` 并记录版本（§11 B-1）。

执行人（DSH）：`DSH`　日期：Gate A v1.1 冻结轮次
