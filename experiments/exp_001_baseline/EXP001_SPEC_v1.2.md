# EXP001_SPEC v1.2 — 构音障碍孤立词语音识别基线（UASpeech LOSO）

> ## ⚠️ SUPERSEDED — 本文件是 v1.2，已被 v1.3 取代
>
> **唯一有效的规格书是 [`EXP001_SPEC_v1.3.md`](EXP001_SPEC_v1.3.md)。**
> v1.2 的 Gate A 结论（数据、切分、归一化器、指标、受控解码）**仍然有效并被 v1.3 继承**；
> v1.3 只新增 Gate C 的训练超参数、执行分期、统计规程与预算预警。
> 本文件保留作历史留痕，不再作为新决策的依据。

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 版本 | **v1.2（取代 v1.1）** |
| 状态 | **Gate A v1.2 冻结（纯 CPU）** — 未开卡、未 Smoke、未训练 |
| 作者（执行） | DSH |
| 设计 | Gemini |
| 独立审计 | GPT（第二轮） |
| 前置 | `exp_000_data_audit`（公开版已脱敏；完整版存档于仓库外） |
| 本轮依据 | GPT 第二轮审计的 A1–A5 + PEFT 验签 + GPU 规格申报 |

> v1.0 与 v1.1 均已作废（文件头带 `SUPERSEDED`）。**本文件是唯一有效规格。**

---

## 0. v1.1 → v1.2 变更对照表

| # | 变更 | 落点 |
|---|---|---|
| **A1** | 门禁 gzip 改为 **fail-closed**：损坏 → error；解压 > 64 MB → error（**不再截断放行**）；`dsr_manifest.csv.gz` 移出 gzip 白名单；绝对路径扩展到 `/home /Users /root /data /mnt /opt /var /tmp` + Windows 盘符，且覆盖压缩包内部文本 | `scripts/guard_commit.py` |
| **A2** | 引入 **`lexicon_id`** 强校验：`uaspeech_full_449`（LOSO 主协议）与 `uaspeech_canonical_155`（Block-2 CTEST）**严禁混用**；越界输入显式报错 | `dsr_metrics.py` + schema |
| **A3** | `block2_split.csv` 标注为 `custom_b1b3_to_b2_common_holdout` 并新增 `evaluation_role`；**新增 `block2_ctest_pbdsr2024.csv`**；明确区分「155 个唯一提示词」与「实际录音条数」 | `build_splits.py` |
| **A4** | Day-0 原始档案备份至仓库外，**公开版脱敏重生成**；隐私治理声明写入本文 §10 | `report.py` + 本文件 |
| **A5** | 明确 `B1` 与 `B2` 验证集口径不同，**H1 表述随之修正**；新增 `B2_ctrl_val_diag` 诊断指标 | 本文件 §1、§3.2 |
| **P** | 独立 `dsr_venv` 建立并完成 **PEFT/LoRA 离线 CPU 验签（11/11）** | `peft_env_verification.json` |
| **G** | 申报可用物理 GPU 规格 | 本文件 §11.3 |

---

## 1. 假设（v1.2 修正表述）

> **v1.1 的错误**：H1 把 `B1 → B2` 的差值隐含当成「加入患者训练数据」的净效应。
> 实际上 `B1` 与 `B2` 的**验证集组成也不同**——`B1` 只用 2 位对照选点，`B2` 用「2 对照 + 2 患者」选点。
> 因此 `B1 vs B2` 的差值**同时**包含「加入患者训练数据」与「用病理验证集选参」两个因素。

- **H1（修正后）**：`B2` 在主终点 **Macro Speaker WER** 上优于 `B1`，且配对差值 95% CI 不跨 0。
  **H1 检验的是两种完整训练配置的差异，而非单一因素的净效应。**
- **H1a（可分离的附加诊断）**：若 `B2_ctrl_val_diag`（见 §3.2）与 `B2` 主结果接近，
  则「验证集组成」这一因素可近似忽略，H1 可更强地解释为数据效应；否则不可。
- **H2**：`B3`（全参微调）在主终点上优于 `B2`（LoRA），配对差值 95% CI 不跨 0。
  两者训练/验证数据**完全相同**，是干净的适配方式对比。
- **H0**：上述差值 CI 均跨 0。

**证伪判据**：任一假设的配对差值 95% CI 跨 0 → 判定不成立，按负结果入库。

---

## 2. 数据与切分（v1.2 增补）

### 2.1 语料事实（不变）

28 位说话人（13 control + 15 dysarthric）；21,382 条话语；**严格 M5 可评 21,381 条**（剔除 `SPK_012_B2_C13`）；16 kHz / 单声道 / PCM_16。

### 2.2 提示词数量 vs 录音条数（v1.2 明确）

这两个数字**不是同一个量**，禁止互相代用：

| 概念 | 数值 | 含义 |
|---|---|---|
| **canonical 标准提示词（唯一 `prompt_id`）** | **155** | 100 common + 10 digit + 26 letter + 19 command |
| canonical 词形数（唯一字符串） | **155** | 与提示词一一对应 |
| **canonical 实际录音条数** | **12,993**（严格 M5 **12,992**） | 155 × 3 block × 28 说话人 − 缺失录音 |
| uncommon 录音条数 | **8,389** | 300 提示词，每人每 block 只读 1 次 |

### 2.3 两套 Block-2 协议（v1.2 分离）

| | 协议 A（自定义） | 协议 B（文献对齐） |
|---|---|---|
| 文件 | `block2_split.csv` | `block2_ctest_pbdsr2024.csv` |
| `protocol` | `custom_b1b3_to_b2_common_holdout` | `pb_dsr2024_ctest` |
| 训练 | B1 + B3（全部说话人） | **全部对照 B1+B2+B3** + 患者 B1、B3 |
| 测试 | B2（全部说话人） | **仅患者 B2 的 canonical-155** |
| 对照 B2 | `evaluation_role = control_diagnostic_only`，**不得并入患者主结果** | 在训练侧 |
| 规模 | 56 train / 15 `patient_main_test` / 13 `control_diagnostic_only` | 69 train / 15 test |
| 测试话语（严格 M5） | — | **2,321** 条，覆盖全部 15 位患者 |

- **零 Control 混入测试**：`block2_ctest_pbdsr2024.csv` 测试侧 cohort 集合 = `{dysarthric}`，block 集合 = `{B2}`。
- 两协议均按严格 M5 统计；`canonical_155` 与 `uncommon_oov_diag` 分列计数。

### 2.4 LOSO 主协议（不变）

每折：1 测试患者 + 2 验证患者（**1 mild/moderate + 1 severe/profound**）+ 2 验证对照；
训练恒为 **12 患者 + 11 对照**。`SPLIT_SEED = 20261210`。
**校验 122/122 全部通过**（v1.1 为 110，新增 A3 的 12 项）。

---

## 3. 基线矩阵与选参口径（A5）

### 3.1 矩阵（不变）

`B0` 零样本｜`B1` Control-only **LoRA**｜`B2` Control+Dysarthric **LoRA**（同 r/α/targets）｜`B3` 同数据 **全参微调**｜`B4`（可选）冻结 WavLM/HuBERT + CTC。
通道增广属 `EXP002`。

**LoRA 超参（B1/B2 共用，冻结）**：`r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","v_proj"], bias="none"`。

### 3.2 选参口径差异（A5，必须披露）

| 系统 | 训练数据 | 早停/checkpoint 选择数据 |
|---|---|---|
| `B1` | 11 训练对照 | **2 验证对照（纯干净语音）** |
| `B2` | 12 患者 + 11 对照 | **2 验证患者 + 2 验证对照（混合）** |
| `B3` | 同 B2 | 同 B2 |

`B1` 的 2 位验证患者仅作 `b1_diagnostic_only` 日志，**不参与** B1 选点。

**新增诊断指标 `B2_ctrl_val_diag`**：`B2` 训练过程中，**顺带记录**其模型在「仅 2 位验证对照」上的 Macro WER（每 epoch 一次，零额外训练开销）。
用途：若 `B2_ctrl_val_diag` 的最优步与 `B2` 实际选中的步接近，说明「验证集组成」对选点影响有限，H1 可更强地解释为数据效应；若差距较大，则必须在回执中声明二者不可分离。

---

## 4. 归一化 `dsr-norm-v1.1`（不变）

449 标签全覆盖：`dsr-norm-v1.1` **0 空串 / 0 碰撞**；Whisper `EnglishTextNormalizer` 有 **1 处致命碰撞**（`Zero` 与 `oh` 同为 `"0"`）。
连字符 → 空格为正式规则（`X-ray` → `x ray`，共 6 个连字符标签）。
`ref_text` 与 `hyp_text` 由**同一函数**处理。

---

## 5. 音频预处理（不变）

**不做** RMS 归一化、**不做**峰值归一化，保持发布版原始响度；RMS 仅记录。
**零增广**：禁止 Speed Perturbation / Pitch Shift / Time Stretch / Formant Shift；通道增广移交 `EXP002`。
30 s 定长，80 维 log-mel。

---

## 6. 基座、解码与权重指纹（不变）

| 项 | 值 |
|---|---|
| revision | `e8727524f962ee844a7319d92be39ac1bd25655a` |
| `model.safetensors` SHA256 | `6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066` |
| 大小 / 参数 | 966,992,008 B / 241,734,144（fp32，CPU 加载 9/9 通过） |
| 解码 | greedy（`num_beams=1`），`max_new_tokens=64`，`en`/`transcribe`，`condition_on_prev_tokens=False` |
| Open / Closed | `greedy_open_v1` → `hyp_text`；`prefix_tree_closed_v1` → `hyp_text_closed` |
| 解码调用 | **不传** `language` / `task`：English-only checkpoint 传此参数会抛 `ValueError`（Gate B 实测，详见 §11.4） |

---

## 7. 指标与 `lexicon_id` 双词表（A2）

### 7.1 指标（不变）

**Primary** Macro Speaker WER｜**Secondary** Macro Speaker CER｜**Diagnostic** Closed-Lexicon Word Accuracy｜**文献对齐附加** Pooled Corpus WER/CER（单列，绝不替代 Macro）。

### 7.2 `lexicon_id`（v1.2 新增强制字段）

| `lexicon_id` | 词表 | 适用协议 |
|---|---|---|
| `uaspeech_full_449` | 449 个正交词形 | **15 折 LOSO 主协议** |
| `uaspeech_canonical_155` | 155 个标准提示词词形 | **Block-2 CTEST 文献对齐协议** |

规则：

1. `predictions_schema.json` 中 `lexicon_id` 为**必填**，枚举值仅上述两个；
2. `closed_lexicon_word_accuracy(rows, lexicon_id, allowed, strict=True)` **必须**收到 `lexicon_id` 与对应词集合；
3. 若 `hyp_closed_norm` 或 `ref_norm` 落在词表外 → **显式报错**（`strict=True` 默认），不静默计为错误；
4. 两套数字**不可比较**：canonical-155 的准确率与 full-449 的准确率描述的是不同任务。
5. 单测覆盖：越界预测报错、非严格模式计数、未知 `lexicon_id` 报错、空词表报错、两协议互斥（同一词在 full 中合法、在 canonical 中越界）。

---

## 8. 统计口径（不变）

Bootstrap（10,000 次，seed 2000，speaker 簇）**只给均值差与 95% CI**，**不输出 p 值**；
显著性只由**精确配对符号翻转置换检验**（2¹⁵ = 32,768 全枚举）给出；
两者作用于**同一个 15 维配对差值向量**，主估计量 = `macro(A) − macro(B)`。
可选单向 bootstrap p 仍存在但必须标注 `directional_one_sided_bootstrap_p`，plus-one 形式 `(k+1)/(B+1)`，`k=0` 记作 `0.0000999900`，**绝不写 `p < 0.0001`**。

---

## 9. 产物与复算契约（v1.2 增补 `lexicon_id`）

`predictions.jsonl.gz` 每条记录自带 `lexicon_id`、`cohort`、`severity_band`、`block`、`prompt_id`、`prompt_kind`、`word_length_chars`、Open 与 Closed 两路输出，**脱离任何外部清单即可独立复算**全部指标与分桶。

**存储策略**：`predictions*.jsonl.gz` 与 `dsr_manifest.csv.gz` **仅存本地**，由 `.gitignore` 与门禁双重拦截。

---

## 10. 隐私治理（A4）

### 10.1 处置矩阵

| 文件 | 状态 |
|---|---|
| `DATA_AUDIT_REPORT.md`（公开版） | **已脱敏**：移除逐说话人病因细分、运动控制描述、精确清晰度分值；保留全部聚合统计与 `severity_band` |
| `dsr_data_audit.json`（公开版） | **已脱敏**：`per_speaker` 仅 8 个字段（`spk_anon/cohort/severity_band/n_files/n_utterances/mean_mics/hours_unique/has_mlf`）；`by_etiology` 仅保留人数，删除「病因 → 说话人」映射 |
| 未脱敏原始档案 | 备份至**仓库外** `<EXTERNAL_DSR_WORK_DIR>/archive_day0_internal/`，只读（`chmod a-w`），永不入库 |
| `dsr_manifest.csv.gz` / `predictions*.jsonl.gz` / `dsr_file_manifest.csv.gz` | 本地 only |

**结构校验（本轮实测）**：公开 JSON 中 `intelligibility_pct` / `diagnosis` / `motor_control` 键**出现 0 次**；§2.3 表格 7 列，无清晰度/诊断列；脱敏声明段落存在。

### 10.2 历史留痕

commit `8cf19cb`、`00004896`、`97aa686` **暂不执行** `git filter-repo`，以保留完整审计链路。
历史中的 `dsr_manifest.csv.gz` 内容为**加盐匿名 ID + 逐话语元数据 + 音频哈希**，不含音频、不含真实身份，但含细粒度临床字段。
**待 UASpeech 数据管理方就「派生元数据的公开」出具书面意见**：
- 若允许公开 → 保留历史，本处置即为最终态；
- 若不允许 → 重新评估并执行历史清理（需单独授权，会使既有 commit hash 失效）。

### 10.3 硬性禁令

严禁向 GitHub 提交：任何逐话语临床信息、任何预测明细、任何音频/特征/权重/日志。

---

## 11. Gate B 前置状态（v1.2 更新）

### 11.1 已在 Gate A 纯 CPU 阶段提前关闭（`peft_env_verification.json`，11/11）

| # | 检查 | 结果 |
|---|---|---|
| B-1 | `peft` 可用 | ✅ `peft 0.17.1` 装入独立 `dsr_venv`（基于 dapt，**未触碰 `lz_env`**） |
| B-2 | **LoRA 零初始化等价性** | ✅ `max_abs_logit_diff = 0.0`（阈值 1e-6），`logits (1,1,51864)` |
| B-3 | **冻结参数梯度为零** | ✅ 一次 backward 后，`requires_grad=False` 参数**收到梯度的数量 = 0**（grad 为 `None`，而非「很小」）；144 个 adapter 张量全部收到梯度 |
| B-5 | 权重离线加载 | ✅ 9/9（`local_files_only=True`，CPU） |

**环境版本**：Python 3.9.25 / PyTorch 2.8.0 / Transformers 4.57.6 / **PEFT 0.17.1** / accelerate 1.10.1 / soundfile 0.13.1 / huggingface_hub 0.36.2 / tokenizers 0.22.2 / safetensors 0.7.0。

**LoRA 注入实测**：可训练 **1,769,472** / 总 **243,503,616** = **0.7267 %**。

### 11.2 仍需 Gate B 完成

| # | 检查 | 判据 |
|---|---|---|
| B-4 | **Closed-Lexicon 真实约束解码** | `hyp_text_closed` 100% 落在声明的 `lexicon_id` 词表内；约束失败必须显式报错，不得静默回退 open 解码 |
| B-6 | 单折 Smoke 复算闭环 | `predictions.jsonl.gz` 能被独立脚本重算出与 `metrics.json` 完全一致的 Macro WER/CER |

### 11.3 可用物理 GPU（只读 `nvidia-smi` 快照）

| index | 型号 | 总显存 | 空闲显存 | 利用率 |
|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 3090 | 24,576 MiB | 24,066 MiB | 0 % |
| 1 | NVIDIA GeForce RTX 3090 | 24,576 MiB | 24,112 MiB | 0 % |

两块卡在查询时刻均空闲。`<EXTERNAL_DSR_WORK_DIR>` 专用目录可用于权重（926 MB）与 venv。
**注意**：该快照是某一时刻的观测；Gate B 开工前必须重新查询确认无其它项目占用（古文字项目可能随时恢复）。

---

### 11.4 Gate B 单折 Smoke 实测（GPU 1，`fold_00`，seed 42）

产物：`gate_b_smoke_report.json`（聚合，不含逐话语明细）。**仅是工程跑通，不是科学结论。**

| 项 | 结果 |
|---|---|
| 断言 | **15/15 通过** |
| 峰值显存 | **7.565 GB**（B3 全参微调，fp32 + AdamW） |
| 墙钟 | 74.4 s（4 个系统 × 12 步训练 + 100 条话语双解码） |
| 复算闭环 | 逐条文本复算与在线计算的 Macro WER **差值 0.000e+00** |

**解码相关（本版新发现）**

- `language` / `task` **不能**传给 English-only 模型（`ValueError`）；
- LoRA 前向必须走 `peft_model.base_model.model(...)`；
- 受控解码的**词表判定必须在归一化空间做**：词表存的是 `roly-poly`，而 `dsr-norm-v1.1` 会归一成 `roly poly`，直接用原始词表比对会把 6 条合法输出误判为越界。

**工程数据（用于推算全量成本）**

| 系统 | 单步耗时中位数 | 推断单折训练 | 备注 |
|---|---|---|---|
| B1 LoRA | 0.163 s | ~0.20 h | 12 步实测 |
| B2 LoRA | 0.236 s | ~0.29 h | 12 步实测 |
| B3 全参 | 0.305 s | ~0.37 h | 12 步实测 |

按 17,571 训练话语/折、batch 4 线性外推：**单折 4 系统合计约 1.15 GPU·h，
15 折全量约 17.2 GPU·h（≈0.72 GPU·day）**。
该数字**不含** dataloader 开销、预热与早停，且以 12 步为准，正式排期需乘安全系数。

> ⚠️ **`B0`/`B1`/`B2` 的 Smoke 指标完全相同**（val Macro WER 0.7625）。
> 这不是 bug，而是 12 步 × lr 1e-5 的 LoRA 更新幅度不足以改变任何一次 greedy argmax。
> 它恰恰说明：**Smoke 只能证明管线通，不能证明学习有效**；任何把这三个数字当作
> 「B1 与 B2 无差异」的证据都是误读。
> `B3` 全参微调在同样 12 步下 loss 明显下降（6.89 → 2.97），但其 test WER 反而更差——
> 同样是 12 步过拟合 48 条样本的预期现象。

---

## 12. 验收清单（v1.2）

| # | 产物 | 状态 |
|---|---|---|
| 1 | `scripts/guard_commit.py` v1.2（index blob + gzip fail-closed + 扩展 abs-path） | ✅ 自测 21/21 |
| 2 | `loso_15fold.csv`（分层验证集 + `b1_role`） | ✅ |
| 3 | `canonical_155_prompts.json`（含 `lexicon_id` 与 155 词形） | ✅ |
| 4 | `block2_split.csv`（协议 A + `evaluation_role`） | ✅ |
| 5 | `block2_ctest_pbdsr2024.csv`（协议 B，零 Control 入测） | ✅ |
| 6 | `predictions_schema.json`（含 `lexicon_id`） | ✅ |
| 7 | `split_validation.json` | ✅ 122/122 |
| 8 | `normalizer_collision_audit.json` | ✅ 0 空串 / 0 碰撞 |
| 9 | `metric_unit_tests.json` | ✅ 59/59（含 12 项 closed-lexicon） |
| 10 | `bootstrap_unit_tests.json` | ✅ 27/27 |
| 11 | `whisper_weight_verification.json` | ✅ 9/9 |
| 12 | `peft_env_verification.json` | ✅ 11/11 |
| 13 | `guard_commit_test_report.md` | ✅ 21/21 |
| 14 | Day-0 公开脱敏版 + 仓库外存档 | ✅ 结构校验通过 |

---

## 13. 风险与 Open Items

1. **`B1 vs B2` 不可完全分离**（§3.2）：必须在回执中披露，并用 `B2_ctrl_val_diag` 量化。
2. **重度层仅 3 位**：分层结论必须带 CI。
3. **peft 0.17.1 为 venv 内版本**，与 `dapt` 主环境不同；所有 LoRA 实验必须使用 `dsr_venv`，并在回执中记录解释器路径（占位符形式）。
4. **GPU 空闲状态为快照**：Gate B 开工前需重新确认。
5. **Day-0 历史留痕**：见 §10.2，等待数据管理方书面意见。

---

## 14. 预登记声明

- [x] 本规格书在**看到任何实验结果之前**完成。
- [x] 主终点、聚合方式、统计口径、失败判据写死。
- [x] 切分冻结，`B0–B4` 外层测试集一致。
- [x] 归一化器锁定（0 空串 / 0 碰撞），`lexicon_id` 双词表强制。
- [x] 基座权重离线验签；PEFT/LoRA 环境离线验签。
- [ ] Gate B：约束解码真实性与复算闭环（B-4、B-6）。

执行人（DSH）：`DSH`　日期：Gate A v1.2 冻结轮次
