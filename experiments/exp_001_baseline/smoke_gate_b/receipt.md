# RECEIPT — Gate B 单折标准化 Smoke

## 0. 一句话结论

在授权 `DSR-EXP001-GATEB-B051109-GPU1` 框架下，EXP001 的 B0–B3 四条基线在**物理 GPU 1** 上完成
单折（`fold_00`）、单种子（42）、≤64/16/32/5 规模的端到端 Smoke：**23/23 断言通过**，
峰值显存 **7.569 GB**，纯文本复算与在线计算**完全一致（Δ = 0）**。
这是一次**工程验收**，不是性能结论。

**判定**：Gate B 工程门控 **PASS**；不涉及任何 H1/H2 的科学判定。

---

## 1. 身份与可追溯性

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 阶段 | Gate B（单折 Smoke） |
| Authorization ID | `DSR-EXP001-GATEB-B051109-GPU1` |
| **P1–P4 代码 commit** | `e3e575a` |
| 规格书 | `experiments/exp_001_baseline/EXP001_SPEC_v1.2.md`（含 §11.4 Gate B 实测） |
| 切分文件 | `loso_15fold.csv`（commit `e3e575a`，P1 修复后 0 错位） |
| 复现命令 | `bash experiments/exp_001_baseline/smoke_gate_b/run.sh` |

## 2. 硬件、环境与零干扰声明

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 ×1（物理 index 1），25.3 GB |
| UUID（脱敏） | `GPU-ab0020f2…6fbf` |
| `CUDA_VISIBLE_DEVICES` | `1` |
| 显存峰值 | 7.569 GB allocated / 7.858 GB reserved |
| PyTorch / Transformers / PEFT | 2.8.0+cu128 / 4.57.6 / 0.17.1 |

- [x] 未执行 `shutdown` / `reboot` / `init`。
- [x] 未修改、删除或移动其它项目（含古文字项目 `exp_020` / `exp_021`）的任何文件。
- [x] 未终止、挂起或抢占其它项目的进程。
- [x] 未使用 `lz_env`；训练与解码全部在独立 `dsr_venv`（peft 0.17.1）中完成。
- [x] 物理 GPU 0 全程保持其它项目原有占用（查询时约 1.4 GB、96% 利用率），未被本实验触碰。
- [x] 开工前以只读 `nvidia-smi` 确认 GPU 1 空闲。

签名：`DSH`　时间：Gate B 标准化 Smoke 轮次

## 3. 预登记终点 vs 实际执行

| 项 | 预登记 | 实际 | 一致 |
|---|---|---|---|
| 折 | `fold_00` | `fold_00` | ✅ |
| 种子 | 42 | 42 | ✅ |
| 训练/验证/测试话语 | ≤64 / ≤16 / ≤32 | 64 / 16 / 32 | ✅ |
| optimizer steps | ≤5 | 5 | ✅ |
| 评测通道 | M5 | M5 | ✅ |
| 归一化 | 无 RMS、无增强 | 无 RMS、无增强 | ✅ |
| `language`/`task` | 不传 | 不传 | ✅ |
| 预测落盘 | 仓库外 | 仓库外 | ✅ |

**Post-hoc 变更**：无。（P1–P4 属授权方在开跑前下达的前置修订，非事后调整。）

## 4. 工程结果

| 项 | 值 |
|---|---|
| 断言 | **23/23** |
| 峰值显存 | 7.569 GB |
| 墙钟 | 31.0 s |
| 受控解码词表内比例 | **100%（4 系统 × 48 条）** |
| Adapter save/reload | logits `max|Δ| = 0.0`，生成逐条相同 |
| 冻结权重 | 未变（12/12、1/1） |
| LoRA 更新 | `lora_B` 范数 0 → 0.003–0.005 |
| 复算闭环 | **Δ = 0.000e+00** |
| 配对完整性 | 12/12 |

**耗时外推**：单折 4 系统 ≈ 0.826 GPU·h；15 折 ≈ **12.38 GPU·h（0.52 GPU·day）**（线性外推，不含 I/O 与早停）。

## 5. 复算方法（给独立审计者）

```bash
# 无需模型、无需音频，仅凭预测文本 + 已提交的折表与词表
python -m src.eval.recompute \
  --preds         <EXTERNAL_DSR_WORK_DIR>/smoke_exp001/predictions_smoke.jsonl.gz \
  --folds         experiments/exp_001_baseline/loso_15fold.csv \
  --fold          fold_00 \
  --lexicon-id    uaspeech_full_449 \
  --lexicon-words experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
  --expect-test-speakers 1 \
  --out           <EXTERNAL_DSR_WORK_DIR>/smoke_exp001/recomputed.json
```

复算会强制执行：词表指纹匹配、`lexicon_id` 一致性、外层测试说话人数**恰为 1**、
各系统 `utt_id` 集合一致、无重复、参考文本一致、编辑距离由文本重算。
任一不满足即**抛异常中止**，不会静默降级。

## 6. 被断言拦截的缺陷（本轮）

1. 前缀树用 `.get()` 遍历而非插入 → 受控解码全 `'!'`；
2. 词表判定在归一化前空间比较 → 6 条合法输出误判越界；
3. 零初始化探针缺 `decoder_input_ids` → Whisper 前向报错；
4. Adapter 重载比对时模型仍在 `.train()` → LoRA dropout 造成假不一致；
5. SPEC v1.1 要求传 `language`/`task` → English-only 模型 `ValueError`。

## 7. 异常与负结果

- 无崩溃、无 OOM、无中断重跑。
- `B0`/`B1`/`B2` 指标完全一致：**5 步预算下的预期现象**，已在
  `metrics_summary.json` 的 `caveat` 与报告 §8 显式说明，不得解读为系统等价。
- `B3` 5 步后 test MacroWER 略差于 B0：48 条样本上的过拟合，预期现象。

## 8. 结论与下一步

- **本次证明了**：数据→训练→双解码→落盘→纯文本复算→门禁 的完整链路在真实 GPU 上可用；
  LoRA 零初始化与 save/reload 的数值等价性成立；受控解码 100% 受词表约束。
- **本次没有证明**：任何基线的优劣、任何统计显著性。
- **下一步**：申请解锁 Gate C —— 15 折 × 种子 {42,43,44} × B0–B3 完整基线。
  按本回执外推约 **13 GPU·h/遍**，三种子合计约 **37 GPU·h**；正式排期需按 I/O 与早停上浮。

## 9. 提交清单

- [x] 11 件产物齐备（本回执 + 报告 + 8 JSON + `run.sh`）
- [x] `metrics_summary.json` 明确标注 Smoke 性质与 B0/B1/B2 相同的原因
- [x] 复算命令可直接照抄执行
- [x] 零干扰声明逐条勾选
- [x] 无绝对路径、无逐话语明细、无 Bootstrap CI、无显著性声明
- [x] `python scripts/guard_commit.py` 通过（产物放行、预测拦截）
