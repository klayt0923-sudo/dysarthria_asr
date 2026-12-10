# EXP001_SPEC — 构音障碍孤立词语音识别基线（UASpeech LOSO）

> ## ⚠️ SUPERSEDED — 本文件是 v1.0，已作废
>
> **唯一有效的规格书是 [`EXP001_SPEC_v1.1.md`](EXP001_SPEC_v1.1.md)。**
>
> 本文件因 GPT Gate A 独立审计（4 项 BLOCKER + 6 项修订）被判为不可用，仅作**历史留痕**保留。
> 已知与 v1.1 冲突、**不得再引用**的表述：
>
> | 本文件（v1.0，作废） | v1.1 的规定 |
> |---|---|
> | `B3` = 混合微调 + 通道增广 | `B3` = 同数据**全参数微调**；通道增广移交 `EXP002` |
> | `B1/B2/B3` 均为全量微调 | `B1/B2` = **LoRA**，`B3` = 全参 |
> | 主终点 = corpus CER（pooled） | 主终点 = **Macro Speaker WER**；CER 降为次要；pooled 单列为文献对齐 |
> | 验证集随机轮换 | 验证集**严重程度分层**（1 mild/mod + 1 severe/prof + 2 control） |
> | 强制 RMS 归一到 −20 dBFS | **取消**归一化，保持发布版原始响度 |
> | `X-ray`「不被拆词」 | 连字符 → 空格，`X-ray` → `x ray`（`dsr-norm-v1.1`） |
> | 报告 Bootstrap p 值 | **删除** Bootstrap p 值；显著性只由精确置换检验给出 |
> | Block-2 含 255 提示词 | 锁定 **canonical 155**，uncommon 单列 OOV 诊断 |
>
> 请勿据本文件设计或执行任何实验。

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 标题 | UASpeech 15 折 LOSO 基线：零样本 / Control-only / 混合微调 三条对照 |
| 状态 | **Gate A 冻结（纯 CPU）** — 未开卡、未 Smoke、未训练 |
| 作者（执行） | DSH |
| 设计 | Gemini |
| 独立审计 | GPT |
| 冻结前置 | `exp_000_data_audit`（Day-0 数据审计） |
| 规格书版本 | v1.0（含 GPT Gate A 追加的 4 项硬约束） |

> **本规格书在跑任何实验之前冻结。** 所有主终点、统计口径、切分与归一化器均已写死；
> 任何事后变更必须记入第 12 节 Post-hoc Log 并在回执中披露。

---

## 0. 一句话目标

在 UASpeech 上建立**唯一一次预登记**的 LOSO 基线：固定 M5 单通道、固定归一化器、
固定 15 折说话人隔离切分，比较 `B0`（零样本）、`B1`（仅对照训练）、`B2`（混合微调）、
`B3`（混合 + 通道增广），用**配对 Speaker-Cluster Bootstrap 95% CI** 与
**2¹⁵ 精确符号翻转置换检验**双栏独立报告。

---

## 1. 假设（可证伪）

- **H1**：在 15 折 LOSO 上，`B2`（12 患者 + 11 对照混合微调）相对 `B1`（11 对照 Control-only）
  的 corpus CER 更低，且**配对差值 95% CI 不跨 0**。
- **H2**：`B3`（在 B2 基础上加训练期通道增广）相对 `B2` 的 corpus CER 更低，配对差值 CI 不跨 0。
- **H0**：上述差值 CI 均跨 0。

**证伪判据**：若任一假设的配对差值 95% CI 跨 0，则该假设判定不成立，按负结果回执入库。

---

## 2. 数据与切分协议（冻结）

### 2.1 语料事实（来自 `exp_000_data_audit`）

| 项 | 值 |
|---|---|
| 语料 | UASpeech（英文孤立词，脑瘫构音障碍 + 对照） |
| 说话人 | 28（**13 control + 15 dysarthric**） |
| 话语总数 | 21,382 |
| 严格 M5 可用话语 | **21,381**（排除 1 条，见 §2.4） |
| 音频 | 16 kHz / 单声道 / PCM_16 |
| 通道 | M2–M8 共 7 路；**评测只用 M5** |
| 文本 | 455 提示词码 → 449 正交词形，Prompt-Shared |

### 2.2 LOSO 折结构（每折）

| 角色 | Dysarthric | Control | 说明 |
|---|---|---|---|
| **test（外层测试）** | **1** | 0 | 该折被留出的患者，`B0–B3` 完全一致 |
| **val（验证 / 早停）** | **2** | **2** | `B2/B3` 的模型选择集 |
| **train（实际训练）** | **12** | **11** | **23 位说话人** |

> ⚠️ **表述红线（强制）**：`B2 / B3` 每折的实际训练集恒为
> **12 位 Dysarthric + 11 位 Control**。
> **严禁**表述为「14 位患者 + 13 位对照全部参与训练」——被留出的 1 位测试患者与
> 2 位验证患者**不参与训练**，2 位验证对照**不参与训练**。

以 `fold_00` 为例（见 `split_validation.json`）：
`train = 17,571 话语`、`val = 3,060 话语`、`test = 750 话语`，合计 **21,381**。

### 2.3 切分生成规则（可复现）

- 文件：`loso_15fold.csv`（长表，15 折 × 28 说话人 = **420 行**），含 `role` 与 `b1_role` 两列。
- 种子：`SPLIT_SEED = 20261210`，对患者与对照**分别**做分层置换，再按环形轮换：
  - fold `k` 的 test 患者 = `P[k]`
  - fold `k` 的 val 患者 = `P[(k+1) % 15]`, `P[(k+2) % 15]`
  - fold `k` 的 val 对照 = `C[(2k) % 13]`, `C[(2k+1) % 13]`
- 性质：每位患者**恰好**当一次测试说话人；任一说话人**永不跨折**。
- 校验：`split_validation.json` 中 **85 项检查全部通过**（含折内互斥、规模、覆盖、M5 严格性）。

### 2.4 严格 M5 与「零回退」

- 评测通道固定 **M5**（唯一 100% 覆盖通道之一）。
- **零回退规则**：缺少 M5 的话语**整条剔除**，绝不回退到 M7/M8 等其它通道。
- 实际影响：**恰有 1 条**被剔除 ——
  `utt_id = SPK_012_B2_C13`（`mics = "7 8"`，无 M2–M6）。
- 由此 21,382 → **21,381** 条可评话语；所有折的分母一致。

### 2.5 block2 协议（次级对照，非主终点）

`block2_split.csv`（28 说话人 × 3 block = 84 行）记录文献标准切分：
**B1 + B3 训练 / B2 测试**。仅用于与文献 CER 做量级比对，**不参与**任何模型选择，
也不得替代 LOSO 作为主结论。

---

## 3. 系统定义（B0–B3）

| 系统 | 训练数据 | 早停 / checkpoint 选择 | 通道 | 角色 |
|---|---|---|---|---|
| **B0** | 无（零样本） | 无 | M5 | 下界参考，不训练 |
| **B1** | **仅 11 位对照** | **仅 2 位对照** | M5 | 干净语音参考 / 域偏移探针 |
| **B2** | **12 患者 + 11 对照** | 2 患者 + 2 对照 | M5 | 主基线 |
| **B3** | 同 B2 | 同 B2 | M5（评测）；M2–M8（仅训练增广） | 主方法 |

**四系统共用同一外层测试集**（每折 1 位被留出患者），保证 `B0–B3` 的 CER 可直接配对比较。

### 3.1 `B1` Control-only 隔离红线（**强制**）

`B1` 是「干净语音」参照，用于度量**病理域偏移**本身的大小。因此：

1. `B1` 的**训练**只允许 11 位训练对照；
2. `B1` 的**早停与 checkpoint 选择**只允许看 2 位验证对照；
3. 该折的 **2 位验证患者仅作独立诊断日志**（`b1_role = b1_diagnostic_only`），
   **严禁参与 B1 的任何模型选择、超参选择或 checkpoint 挑选**；
4. 违反上述任一条，`B1` 即退回为「已见病理数据的模型」，其与 `B2` 的差值将**无法**再解释为域偏移效应。

该红线在 `loso_15fold.csv` 中以 `b1_role` 列显式标注（取值：`b1_train` / `b1_val` /
`b1_diagnostic_only` / `b1_not_used` / `outer_test`），并由 `split_validation.json`
的 `b1_isolation` 段与逐折检查共同强制。

---

## 4. 文本归一化（第 9 项必交物结论）

### 4.1 审计结论（`normalizer_collision_audit.json`）

对全部 **449** 个原始标签逐一比对两种归一化器（`openai-whisper 20250625`，纯 CPU）：

| 归一化器 | 空串 | 碰撞组 | 涉及标签 | 唯一输出数 |
|---|---|---|---|---|
| Whisper `EnglishTextNormalizer` | 0 | **1** | **2** | 448 / 449 |
| **`dsr-norm-v1`（本仓库）** | **0** | **0** | 0 | **449 / 449** |

**发现的碰撞**：

```
"0"  ←  {"Zero" (code D0, digit),  "oh" (code CW99, common_word)}
```

Whisper 的 `EnglishNumberNormalizer` 把数字词转成阿拉伯数字，并把 `oh` 也当作 0 的读法。
后果：模型输出 `"0"` 时，对 `Zero` 与 `oh` **同时算对**，CER 被系统性低估——
这正是必须在冻结指标前审计掉的失效。

Whisper 归一化器另外改写了 **19** 个标签，其中既有良性也有语义性变化：

- 全部 10 个数字词（`Zero`→`0` … `Nine`→`9`）、`first`→`1st`、`thirty-five`→`35`
- 连字符拆分：`X-ray`→`x ray`、`able-bodied`→`able bodied`、`ha-ha`→`ha ha`、`re-united`→`re united`、`roly-poly`→`roly poly`
- 英美拼写替换：`moustache`→`mustache`、`ploughshare`→`plowshare`

### 4.2 决策（已冻结）

**`EXP001` 一律使用 `dsr-norm-v1`**，实现于 `src/eval/dsr_metrics.py::dsr_normalize`：

```
Unicode NFKC → 英文小写 → 标点转空格 → 空白规范化
```

- **完整保留**独立语义词 `a / an / the`（它们本身就是被朗读的字母/词，删除即无法评分）；
- **完整保留**字母、数字、缩写的原始标签语义：`0` 不退化成 `zero`，`X-ray` 不被拆词，
  `moustache` 不被改写拼写；
- **`ref_text` 与 `hyp_text` 调用完全同一个函数**（`predictions.schema.json` 中
  `normalizer` 字段被 `const` 锁定为 `dsr-norm-v1`）；
- 已由 `normalizer_collision_audit.json` 验证达成 **0 空串 / 0 碰撞**。

> 采用任务专用归一化器还有第二条理由：它**不随第三方包版本漂移**。
> Whisper 归一化器的行为由 `openai-whisper` 版本决定，而本指标的复算必须与依赖无关。

---

## 5. Whisper 基座锁定

### 5.1 环境版本（实测）

| 组件 | 版本 | 来源 |
|---|---|---|
| Python | 3.9.25 | conda env `dapt` |
| PyTorch | **2.8.0** | `dapt` |
| Transformers | **4.57.6** | `dapt` |
| numpy / pandas / soundfile | 1.26.4 / 2.3.3 / 0.13.1 | `dapt` |
| openai-whisper（仅审计用） | 20250625 | 独立 venv（不污染共享环境） |

Gate A 全程 `CUDA_VISIBLE_DEVICES=""`；上述 torch 仅被导入以读取版本号，**未执行任何 GPU 运算**。

### 5.2 基座模型

- 目标模型：**`openai/whisper-small.en`**（英文专用，12 层，~244M 参数）
- 当前状态：**服务器本地 HF 缓存中不存在该权重**；
  `huggingface.co` 在本机**不可达**（`curl` 超时 rc=124），因此**无法**在本轮解析出
  revision commit SHA，也无法计算权重文件 SHA256。
- 锁定方式（**Gate B 首要核验项**）：

| 项 | 状态 | Gate B 必做 |
|---|---|---|
| `model_id` | 锁定 `openai/whisper-small.en` | — |
| `revision` | **未解析（HF 不可达）** | 首次拉取后记录 `model.safetensors` 所在快照的 commit SHA，写回本节 |
| `model.safetensors` SHA256 | **TBD** | 计算并写回 |
| `config.json` SHA256 | **TBD** | 计算并写回 |
| `tokenizer.json` / `vocab.json` SHA256 | **TBD** | 计算并写回 |

> **门控规则**：Gate B 拉取权重后，**第一件事**是回填上述 SHA256 与 revision；
> 未回填则 Gate B 的 Smoke 结果不得入库。

### 5.3 解码配置（固定，不允许逐折调参）

| 参数 | 值 | 理由 |
|---|---|---|
| `do_sample` | `False` | 确定性 |
| `num_beams` | **`1`（greedy）** | 主结果；beam 会引入额外自由度 |
| `temperature` | 不适用（greedy） | — |
| `max_new_tokens` | **64** | 最长标签 15 字符，BPE 远低于此 |
| `language` | `en`（`.en` 模型隐含） | — |
| `task` | `transcribe` | — |
| `condition_on_prev_tokens` | `False` | 逐条独立，避免上下文串味 |
| `suppress_tokens` | 保留 Whisper 默认表 | 不调 |
| `forced_decoder_ids` | 不设（`.en` 单语模型） | — |
| `return_timestamps` | `False` | 孤立词不需要 |
| 音频 | 16 kHz 单声道，Whisper 标准 80 维 log-mel，30 s 定长（超长裁切、过短补零） | — |
| 响度归一化 | **RMS 归一到 −20 dBFS**（训练与推理一致） | 该发布版已峰值归一化，峰值归一无效 |

---

## 6. 训练配置（B1/B2/B3 共用，唯一变量见 §7）

| 项 | 值 |
|---|---|
| 适配方式 | 全量微调（LoRA 留作 EXP002） |
| batch size | 8，梯度累积 4（等效 32） |
| 学习率 | 1e-5，cosine，warmup 200 步 |
| 优化器 | AdamW（β=0.9/0.999, wd=0.01） |
| precision | bf16 |
| epochs | 上限 10，早停 patience=3 |
| 早停指标 | 当前折 **验证集 corpus CER**（微平均） |
| 种子 | 42 / 43 / 44 |
| 数据增广 | `B0/B1/B2`：无；`B3`：训练期随机通道切换（M2–M8，整条切换，不混音） |

---

## 7. 变量隔离（每个比较只差一个因素）

| 比较 | 唯一差异 |
|---|---|
| `B1` vs `B2` | 训练集是否包含 12 位患者 |
| `B2` vs `B3` | 训练期是否做通道增广 |
| `B0` vs `B2` | 是否微调 |

---

## 8. 评测协议

### 8.1 终点指标（预登记，不得事后替换）

| 优先级 | 指标 | 定义 |
|---|---|---|
| **主终点** | **corpus CER** | `Σ edits_char / Σ n_ref_chars`（微平均，`dsr-norm-v1` 后） |
| 次终点 1 | corpus WER | `Σ edits_word / Σ n_ref_words` |
| 次终点 2 | 分层 CER | 按 `severity_band`：mild / moderate / severe / profound |
| 次终点 3 | 分桶 CER | 按 `prompt_kind`：digit / letter / command / common / uncommon |
| 次终点 4 | 分组 CER | 按 `cohort`：dysarthric test speakers（本协议下测试集恒为患者） |

- **聚合方式写死为微平均**；`metric_unit_tests.json` 中有专门单测证明
  微平均与宏平均不同（1/10 = 0.1 vs 0.5），防止事后偷换。
- 跨折：15 折的**宏平均（每折等权）**，同时报告逐折值。
- 跨种子：mean ± std，**禁止只报最优种子**。

### 8.2 空参考策略

`n_ref_chars == 0` 的话语不计入分母，也**绝不记 0 分**（由单测覆盖）。

---

## 9. 统计计划（两栏独立报告，严禁混用）

### 9.1 主报告：配对 Speaker-Cluster Bootstrap

| 项 | 值 |
|---|---|
| 重采样单元 | **说话人（簇）**，有放回 |
| 次数 `B` | **10,000** |
| 种子 | **2,000** |
| 区间 | 95% percentile CI |
| 主报内容 | **均值差 + 95% CI** |

**p 值规则（强制）**：若附报经验 p 值，一律使用 plus-one 修正

```
p = (k + 1) / (B + 1)
```

- `k = 0`, `B = 10000` → `p = 1/10001`，记为 **`0.0000999900`**（≈ 0.0001），
  **绝不允许**写成 `p < 0.0001`；
- **严禁**把 Bootstrap CI 当作假设检验的 p 值；
- CI 回答「差异有多大」，p 回答「是否存在效应」，两栏分别报告。

### 9.2 补充报告：精确配对符号翻转置换检验

- 利用患者簇数 `N = 15`，**穷举全部 2¹⁵ = 32,768 种**患者级符号翻转，无需蒙特卡洛；
- 统计量：`T(s) = mean(s_i · d_i)`，双侧 p：

```
p_exact = #{ s ∈ {−1,+1}^15 : |T(s)| ≥ |T_obs| } / 32768
```

- 已知基准值（已写进 `bootstrap_unit_tests.json` 单测）：
  - 全零差值 → `p = 1.0`
  - 15 位同号非零差值 → `p = 2/32768 = 0.00006103515625`
- **独立成栏**，与 §9.1 的 CI 并列展示，不合并成单一结论。

---

## 10. 产物与可复算契约

每次实验必须产出：

```
experiments/exp_001_baseline/<fold或汇总>/
  predictions.jsonl.gz   # 逐条，schema 见 predictions_schema.json
  metrics.json           # 汇总 + CI + p（分栏）+ 种子
  receipt.md             # 按 docs/RECEIPT_TEMPLATE.md
  run.sh                 # 一字不差复现
```

`predictions.jsonl.gz` 是唯一真相载体：字段 `ref_norm / hyp_norm / n_ref_chars /
edits_char` 齐备，任何人可仅凭它重算 CER 与全部 CI，**无需音频与权重**。

---

## 11. Gate A 验收清单（9 项，全部已通过）

| # | 产物 | 状态 |
|---|---|---|
| 1 | `EXP001_SPEC.md`（含 4 项追加约束） | ✅ |
| 2 | `loso_15fold.csv`（420 行，含 12+11 与 `b1_role`） | ✅ 85/85 校验 |
| 3 | `block2_split.csv`（84 行） | ✅ |
| 4 | `split_validation.json`（严格 M5 + 零回退） | ✅ 1 条剔除已列明 |
| 5 | `normalizer_collision_audit.json` | ✅ 发现 1 碰撞 → 切换 `dsr-norm-v1` |
| 6 | `predictions_schema.json` | ✅ 含 6 项负例单测 |
| 7 | `metric_unit_tests.json` | ✅ 48/48 |
| 8 | `bootstrap_unit_tests.json` | ✅ 28/28（含 plus-one 与 2¹⁵ 单测） |
| 9 | `guard_commit_test_report.md` | ✅ |

---

## 12. 风险与 Open Items

1. **HF 不可达** → revision 与权重 SHA256 未定，已在 §5.2 登记为 Gate B 首要核验项。
2. **重度层仅 3 位说话人** → 分层 CER 的 CI 会很宽，必须用配对 Bootstrap，不作点估计结论。
3. **5 位说话人通道不全**（最差人均 3.67 路）→ `B3` 通道增广必须按下标对齐，
   缺失通道**不得补零冒充真实通道**。
4. **221 条话语 > 10 s**（最长 56.9 s）→ 训练前按 30 s 裁切或剔除，规则须在回执中固定。
5. **`B1` 红线**是解释域偏移的前提，任何绕过都将使 `B1` vs `B2` 的对比失去意义。

---

## 13. 预登记声明

- [x] 本规格书在**看到任何实验结果之前**完成。
- [x] 主终点、聚合方式、统计方法、失败判据均已写死。
- [x] 未读取外层测试折的任何信息。
- [x] 切分文件与大外层测试集已冻结，`B0–B3` 完全一致。
- [x] 归一化器已审计并锁定，`0 空串 / 0 碰撞`。
- [ ] **Gate B 前置**：回填 Whisper 权重 revision 与 SHA256（§5.2）。

执行人（DSH）：`DSH`　日期：Gate A 冻结轮次
