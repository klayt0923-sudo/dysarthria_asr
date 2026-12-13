# GATE B SMOKE REPORT — EXP001 单折标准化 GPU Smoke

| 字段 | 值 |
|---|---|
| **Authorization ID** | **`DSR-EXP001-GATEB-B051109-GPU1`** |
| P1–P4 代码 commit | `e3e575a` |
| 物理 GPU | 1（RTX 3090），`CUDA_VISIBLE_DEVICES=1` |
| 折 / 种子 | `fold_00` / `42` |
| 性质 | **工程 Smoke，非科学结论** |

> 本报告的每个数字都来自 5 步优化、64 条训练话语与 32 条外层测试话语。
> 它证明的是**管线在真实 GPU 上端到端可跑**，不是任何基线的性能。

---

## 1. 资源上限（GPT 授权额度 vs 实测）

| 项 | 授权上限 | 实测 | 合规 |
|---|---|---|---|
| 训练话语 / 臂 | ≤ 64 | **64** | ✅ |
| 验证话语 | ≤ 16 | **16** | ✅ |
| 外层测试话语 | ≤ 32 | **32**（四系统共用） | ✅ |
| optimizer steps | ≤ 5 | **5** | ✅ |

- 四系统共用**同一批 32 条外层测试话语**；
- `B2` 与 `B3` 训练子集**完全一致**；
- `B1` 严格只用健康对照训练（11 位训练对照中的 64 条）并在 **2 位对照验证说话人**（16 条）上诊断；
- 单通道 M5、无 RMS 归一化、无增强、**不传** `language` / `task`。

## 2. 环境

| 组件 | 版本 |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.8.0+cu128 |
| Transformers | 4.57.6 |
| PEFT | 0.17.1 |
| 设备 | `cuda`，`CUDA_VISIBLE_DEVICES=1` |
| TF32 / cudnn.benchmark | 关闭 / 关闭（确定性优先） |

## 3. 断言：23/23 全部通过

| 断言 | 结果 |
|---|---|
| `caps_respected` | ✅ 64/16/32/5 |
| `b1_trains_on_controls_only` | ✅ 11 位训练对照，无患者 |
| `lora_zero_init_equivalence_gpu` | ✅ `max|Δlogit| = 0.000e+00` |
| `lora_adapter_reload_identical` | ✅ `max|Δlogit| = 0.0`，生成文本逐条一致 |
| `B1/B2_frozen_params_grad_none` | ✅ 0 个冻结参数收到梯度 |
| `B1/B2/B3_grads_finite` | ✅ 无 NaN/Inf |
| `B1/B2/B3_frozen_weights_unchanged` | ✅ 12/12（LoRA）、1/1（B3）张量未变 |
| `B1/B2_lora_adapter_updated` | ✅ 72 个 `lora_B` 由 0 增长到 ‖·‖≈0.003–0.005 |
| `closed_decode_nonempty` ×4 | ✅ 0/48 空输出 |
| `closed_decode_within_lexicon` ×4 | ✅ 48/48 落在 449 词表内 |
| `recompute_matches_inrun_macro_wer` | ✅ `max|Δ| = 0.000e+00` |

## 4. GPU 资源

| 项 | 值 |
|---|---|
| 型号 | NVIDIA GeForce RTX 3090 |
| UUID（脱敏） | `GPU-ab0020f2…6fbf` |
| 总显存 | 25.3 GB |
| **峰值 allocated** | **7.569 GB** |
| 峰值 reserved | 7.858 GB |
| 墙钟 | 31.0 s |

**耗时外推**（5 步线性外推，含 B3 全参）：

| 项 | 值 |
|---|---|
| 平均单步 | 0.2159 s |
| 单条推理 | 0.0849 s |
| 单折 4 系统 | **0.826 GPU·h** |
| **15 折 4 系统** | **≈ 12.38 GPU·h（0.52 GPU·day）** |

> 假设：训练 17,571 话语/折、batch 4；测试 750 话语/折 × 2 解码器。
> **不含** dataloader 开销、预热、早停与 checkpoint 落盘；正式排期请乘安全系数。

## 5. LoRA Adapter 保存 / 重载一致性

`B2` 训练后 `save_pretrained` 到仓库外目录，再挂载到**全新冻结基座**上比对：

| 检查 | 结果 |
|---|---|
| 落盘文件 | `adapter_config.json`、`adapter_model.safetensors`、`README.md` |
| logits 一致性 | `max|Δlogit| = 0.0`（严格相等） |
| 生成文本一致性 | **逐条相同** |

## 6. 受控解码（Full-449）

| 系统 | 解码条数 | 空输出 | 越界 | 词表内比例 |
|---|---|---|---|---|
| B0 | 48 | 0 | 0 | **100.0%** |
| B1 | 48 | 0 | 0 | **100.0%** |
| B2 | 48 | 0 | 0 | **100.0%** |
| B3 | 48 | 0 | 0 | **100.0%** |

词表指纹：`uaspeech_full_449` = `7202749d…`（449 词，`src/eval/dsr_metrics.py` 内冻结）。

## 7. 复算闭环与 fail-closed 配对

| 项 | 结果 |
|---|---|
| 独立复算（仅凭 `predictions.jsonl.gz`，无模型） | **PASS** |
| `max|在线 − 复算|` Macro WER | **0.000e+00** |
| 配对完整性检查 | **12/12 通过** |

配对检查强制：无重复 `utt_id`、各系统 `utt_id` 集合完全一致、`ref_text`/`ref_norm` 一致、
编辑距离**由文本重算**（不盲信缓存字段）、外层测试说话人数**严格等于 1**。

## 8. Smoke 指标（**调试值，不是结果**）

| 系统 | val MacroWER | val MacroCER | val closed Acc | test MacroWER | test MacroCER | test closed Acc |
|---|---|---|---|---|---|---|
| B0 零样本 | 0.7250 | 0.3965 | 0.5000 | 1.0312 | 0.5095 | 0.3750 |
| B1 LoRA（仅对照） | 0.7250 | 0.3965 | 0.5000 | 1.0312 | 0.5095 | 0.3750 |
| B2 LoRA（混合） | 0.7250 | 0.3965 | 0.5000 | 1.0312 | 0.5095 | 0.3750 |
| B3 全参（混合） | 0.7875 | 0.4860 | 0.5625 | 1.0625 | 0.4905 | 0.3750 |

- val = 16 条 / **4 位**说话人；test = 32 条 / **1 位**说话人（`fold_00` 的 `SPK_012`）。
- WER 可 > 1.0：插入数超过参考长度即如此，属正常。
- `B2_ctrl_val_diag_macro_wer = 0.25`（B2 在纯对照验证集上的 Macro WER）。

> ### ⚠️ 必须这样读这三行
>
> **B0 / B1 / B2 指标完全相同不是 bug**。5 步 × lr 1e-5 的 LoRA 更新（`lora_B` 范数仅约 0.003–0.005）
> 不足以翻转任何一次 greedy argmax，因此解码结果逐条一致。
> **这是 Smoke 预算的属性，不是「三个系统等价」的证据。**
> 同理，B3 全参微调在 5 步内 loss 从 6.89 降到 4.81，但其 test MacroWER 反而略差——
> 48 条样本上的过拟合是预期现象。

## 9. 本轮断言抓到的缺陷

| # | 缺陷 | 后果 | 修法 |
|---|---|---|---|
| 1 | `build_trie` 用 `.get()` 遍历而非 `setdefault` 插入 | 前缀树为空 → 受控解码全变 `'!'` | 改为插入 |
| 2 | 词表判定在归一化前空间比较 | 6 条合法连字符输出被误判越界 | 归一化后比较 |
| 3 | 零初始化探针未传 `decoder_input_ids` | Whisper 前向报错 | 显式提供 |
| 4 | Adapter 重载比对时训练模型仍在 `.train()` 模式 | LoRA dropout 激活 → 同一权重看起来不一致 | 两侧先 `.eval()` |
| 5 | SPEC v1.1 §6.3 要求传 `language`/`task` | English-only 模型 `ValueError` | 不传，v1.2 §6 已更正 |

## 10. 本报告**不**证明的事

- 不证明任何基线优劣：样本量 32 条、1 位说话人、5 步优化；
- 不提供置信区间、不做显著性声明（授权明确禁止在 Smoke 阶段输出 15 人 Bootstrap CI）；
- 不外推为 15 折全量实验的预期 CER/WER。

## 11. 产物清单（11 件）

`GATE_B_SMOKE_REPORT.md`、`smoke_config.json`、`gpu_resource_summary.json`、
`training_sanity_checks.json`、`lora_equivalence_check.json`、`closed_lexicon_validation.json`、
`prediction_recompute_check.json`、`metrics_summary.json`、`environment_versions.json`、
`receipt.md`、`run.sh`。

预测明细 `predictions_smoke.jsonl.gz` 存于仓库外，**未入库**（门禁实测拦截）。
