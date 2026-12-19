# RECEIPT — EXP001 Gate C · Phase 1（seed 42，15 折 LOSO）

> **STATUS: EXECUTION COMPLETE — SCIENTIFIC ACCEPTANCE HOLD (EXPLORATORY)**
>
> Phase 1 的 60/60 单元与独立复算已完成；但按 EXP001 v1.4 审计，本归档仅作**探索性证据**
> 使用（历史运行的测试推理使用了末步而非最优步权重、config_phase1.json 的
> max_new_tokens 曾与 YAML 不一致、两处跨会话 GPU·h 已修正为 110.39）。修复见
> experiments/exp_001_baseline/EXP001_SPEC_v1.4.md；Phase 2 暂缓。

## 0. 一句话结论

在授权 `DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42` 下，EXP001 的 B0–B3 四条基线在物理
GPU 1 上完成 **15 折 × 1 种子 = 60 个单元**：Macro Speaker WER 从 B0 的 **1.1768** 降到
B1 **0.7858**、B2 **0.5652**、B3 **0.3906**。三项主假设
`H1: B2−B1 = −0.2206`（95% CI [−0.3241, −0.1274]）、
`H2: B3−B2 = −0.1745`（[−0.2196, −0.1306]）、
`H3: B2−B0 = −0.6117`（[−0.8164, −0.4452]）在精确符号翻转检验下 p ≤ 6.71e-04，
**Holm 校正后均 < 0.001**。

**判定**：**H1、H2、H3 均成立**（α=0.05，Holm，m=3）。按 SPEC v1.3 §5.2，p 值检验
「15 位测试患者间效应一致性」，不是总体推断；主结论以 CI 与效应量为主。

---

## 1. 身份与可追溯性

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 协议 | `loso_15fold_v1_1` |
| 规格书 | `experiments/exp_001_baseline/EXP001_SPEC_v1.3.md` |
| 冻结配置 | `gate_c_config.yaml`（与 `gate_c/config_phase1.json` 一致） |
| **运行代码 commit** | `a4364b5`（含 `c7e77d2` B1 选点修复、`ba04e1e` 验证去重与门控修复） |
| 工作区是否干净 | 运行期间节点工作区干净（HEAD=`a4364b5`）；本交付物为随后的文档提交，不改运行代码 |
| 随机种子 | `42`（Phase 1 单种子） |
| 授权 ID | `DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42` |
| 运行开始 / 结束 | `2026-12-13T17:57:17+08:00` → `2026-12-19T10:42:27+08:00` |
| 复现命令 | `bash experiments/exp_001_baseline/gate_c_phase1/run.sh` |
| 数据切分 | `experiments/exp_001_baseline/loso_15fold.csv`（15 折 LOSO，M5） |

> 本回执与 `metrics_summary.json` 对应同一运行代码 `a4364b5`。

---

## 2. 硬件、环境与零干扰声明

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 ×1（物理 GPU 1，`CUDA_VISIBLE_DEVICES=1`） |
| UUID（脱敏） | `GPU-ab0020f2…6fbf` |
| 显存峰值（观测） | 约 8.9 GB reserved（评估时 `nvidia-smi` 采样；B2/B3 均 < 24 GB） |
| PyTorch / Transformers / PEFT | 2.8.0+cu128 / 4.57.6 / 0.17.1（Python 3.9.25） |
| 精度 | 训练 bf16 autocast；评估 fp32 |
| 预算 | 历史账本 **106.9 GPU·h** / 重建修正 **110.39 GPU·h**（B0 0.48 / B1 31.61 / B2 53.07 / B3 25.23；`fold_01/B1` 与 `fold_08/B1` 的跨会话续跑前段已按会话日志重建，原始日志段的 sha256 与起止时间登记在 `resource_summary.json`） |

### 2.1 零干扰声明

- [x] 本次实验**未**执行 `shutdown` / `reboot` / `init 0` / `init 6`。
- [x] 本次实验**未**修改、删除或移动其它项目（含古文字项目）的任何文件。
- [x] 本次实验**未**终止、挂起或抢占其它项目的进程。
- [x] 本次实验**未**使用 `lz_env`；训练与解码全部在独立 `dsr_venv` 中完成。
- [x] 物理 GPU 0 全程由其它项目占用，**未被本实验触碰**。
- [x] 每次启动以只读 `nvidia-smi` + UUID 校验确认 GPU 1 空闲（`GPU-ab0020f2`）。
- [x] 共享根盘曾被其它用户数据写满；本实验只清理了**自己的**产物（迁移快照目录），
      未删除任何他人文件。

签名：`DSH`　时间：`2026-12-19`

---

## 3. 预登记终点 vs 实际执行

| 项 | 预登记 | 实际 | 一致 |
|---|---|---|---|
| 主终点 | Macro Speaker WER | Macro Speaker WER | ✅ |
| 次终点 | Macro Speaker CER | Macro Speaker CER | ✅ |
| 折数 | 15 | 15 | ✅ |
| 种子 | 42 | 42 | ✅ |
| 系统 | B0–B3 | B0–B3 | ✅ |
| 通道 / 归一化 / 增强 | M5 / `dsr-norm-v1.1` / 无 | 同 | ✅ |
| 有效 batch / 精度 | 16 / bf16 | 16 / bf16 | ✅ |
| 验证频率 / 早停 | 0.5 epoch / patience 4 次评估 | 同 | ✅ |
| 解码 | greedy 16 tokens，不传 language/task；闭集 449 词 | 同 | ✅ |
| 统计 | 配对 bootstrap B=10,000 seed=2000；2¹⁵ 精确置换；Holm（m=3） | 同 | ✅ |

**Pre-registered 变更**：仅 §5 中的 D-1（B1 选点修复）与 D-2（验证去重，零数值变化）。
两者均已披露并经授权方裁决/批准。

---

## 4. 主结果

### 4.1 主表（15 位测试说话人宏平均，seed 42）

| 系统 | Macro WER | Macro CER | Pooled WER | Pooled CER | 闭集词准确率 |
|---|---|---|---|---|---|
| B0 零样本 | 1.1768 | 0.6708 | 1.1766 | 0.6702 | 42.17% |
| B1 Control-only LoRA | 0.7858 | 0.5057 | 0.7854 | 0.5053 | 48.80% |
| B2 Mixed LoRA | 0.5652 | 0.4279 | 0.5646 | 0.4273 | 53.18% |
| B3 Mixed 全参 | **0.3906** | **0.3424** | **0.3899** | **0.3417** | **62.44%** |

闭集解码词表 `uaspeech_full_449`（指纹匹配），越界/空假设 0；每系统 11,436 条。

### 4.2 配对差值（Macro Speaker WER，候选 − 参照）

| 假设 | 对比 | Δ | 95% CI（bootstrap, B=10,000, seed=2000） | 精确 p | Holm p | CI 跨 0 |
|---|---|---|---|---|---|---|
| **H1** | B2 − B1 | −0.2206 | [−0.3241, −0.1274] | 22/32768 = 0.000671 | 0.000671 | 否 |
| **H2** | B3 − B2 | −0.1745 | [−0.2196, −0.1306] | 2/32768 = 6.10e-05 | 0.000183 | 否 |
| **H3** | B2 − B0 | −0.6117 | [−0.8164, −0.4452] | 2/32768 = 6.10e-05 | 0.000183 | 否 |

- 检验方法：配对 speaker bootstrap（B=10,000，seed=2000）给 95% CI；精确符号翻转置换
  （2¹⁵=32,768 全枚举，双侧）给 p；三项按 Holm-Bonferroni（m=3，α=0.05）校正。
- 方向：Macro WER 上 B2 在 12/15 折优于 B1（3 折略逊），B3 在 15/15 折优于 B2，
  B2 在 15/15 折优于 B0。
- **跨种子稳定性**：不适用——Phase 1 仅 seed 42；Phase 2（43/44）未启动。

---

## 5. 分桶结果（聚合，n = 桶内测试说话人数）

> 逐折 / 逐说话人 WER 明细与逐话语预测按数据最小化**不公开**；分桶 JSON 均给出 `n`。

### 5.1 按严重程度（`severity_analysis.json`）

| 严重程度 | n（说话人） | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| mild | 5 | 3,825 | 0.4592 | 0.1946 | 0.1770 | 0.0652 |
| moderate | 3 | 2,280 | 1.1957 | 0.7259 | 0.5146 | 0.2715 |
| severe | 3 | 2,295 | 1.5675 | 1.0647 | 0.7232 | 0.4373 |
| profound | 4 | 3,036 | 1.7667 | 1.3604 | 0.9699 | 0.8519 |

（表内为各桶 Macro Speaker WER；15 位测试说话人全部为 dysarthric。）

### 5.2 按提示词类型（`prompt_kind_analysis.json`，各桶 n=15 位说话人）

| 类型 | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|
| letter | 1,170 | 1.1506 | 0.8576 | 0.5630 | 0.3062 |
| digit | 450 | 0.7356 | 0.5600 | 0.4889 | 0.4111 |
| common_word | 4,495 | 0.8273 | 0.5605 | 0.4376 | 0.3906 |
| uncommon_word | 4,489 | 1.6017 | 1.0252 | 0.7140 | 0.4181 |
| command_word | 832 | 1.0128 | 0.7080 | 0.4850 | 0.3522 |

### 5.3 按词长（`word_length_analysis.json`，各桶 n=15 位说话人）

| 词长（归一化字符） | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|
| 1–3 | 2,722 | 0.7838 | 0.5292 | 0.4249 | 0.3703 |
| 4–6 | 5,349 | 1.0231 | 0.7235 | 0.5442 | 0.3931 |
| 7–9 | 2,225 | 1.5520 | 0.9747 | 0.6750 | 0.3943 |
| 10+ | 1,140 | 2.0786 | 1.3060 | 0.7761 | 0.4188 |

### 5.4 Bad Case 分析

按数据最小化要求**不公开**真实患者文本样例与逐话语条目；本回执不包含该项。所需
逐话语数据保留在仓库外由持有者审计。

---

## 6. 偏差披露

### D-1 — B1 选点口径（已修复并重跑）

最初实现让 B1 与 B2 共用「2 患者 + 2 对照」混合验证 Loss 判 best/patience，违反
SPEC v1.3 §2「B1 的验证与选点严格只用 2 位对照」。2026-12-14 修复：`val_ids` 在
前向前收窄到对照队列（**1,530 句**）；从账本与预测清除 `fold_00|B1|42`、
`fold_01|B1|42` 并**从头重跑**（预测 4,530 → 3,015 行，快照按完成清理策略已不存在）。
`fold_00|B1` 因此从 4.5 epoch / best 1.7311（混合口径）变为 9.0 epoch / best **0.0671**
（纯对照口径）——修复实质性改变 B1 模型。修复后 **15 折 B1 全部零患者验证泄漏**。
证据：commit `c7e77d2`；历史记录 `experiments/exp_001_baseline/GATE_C_DEVIATIONS.md`。

### D-2 — 验证去重（零数值变化）

原 `evaluate()` 先对 3,060 句混合验证集前向，再对每个对照说话人重复前向（2×765 句）；
`evaluate_validation()` 每条验证句只前向一次，对照那次同时供混合指标与 C0-4：
每次评估 **4,590 → 3,060 次前向（−33%）**。A/B（`scripts/ab_validation.py`，旧路径
`d80b004`，权重 `fold_00|B2|42 @ step 2745`，全 3,060 句，GPU）：

| 量 | 差 |
|---|---|
| 混合验证 Loss | **1.03e-08**（1.2264911939831566 → 1.2264912042335574） |
| 对照说话人 Loss（2 人） | **0.0** |
| 对照 WER / 生成假设 | **逐位 / 逐条相同** |
| C0-4 加权 Loss | **0.0** |

唯一变化是混合 Loss 末位（同一 token 加权均值按说话人重结合）；**评估保持 fp32**，
未引入 bf16 评估。`fold_00` 全程在去重前路径，`fold_01–fold_14` 在去重后路径。

### 运行事故（非规格偏差）

- 共享根盘写满导致 `fold_08|B1` 快照写入失败退出；原子落盘保住 step 4471 快照，
  迁移 `ckpt_state` 后从该快照续跑，**无数据丢失、未重跑已完成单元**。
- 操作员于 2026-12-14 暂停一次，`fold_01|B1` 从 step 1841 续跑。
- Stage C1 门控首轮 8/10 的两个失败均为门控脚本 bug（词表归一化 / 快照剪枝），
  修正后在真实产物复测 10/10。

---

## 7. 复算说明（给独立审计者）

```bash
# 仅需预测文件（仓库外）、已提交折表 / 清单 / 词表，无需音频与权重：
python -m src.eval.recompute_full_loso \
  --preds         <EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/predictions_seed42.jsonl.gz \
  --folds         experiments/exp_001_baseline/loso_15fold.csv \
  --manifest      experiments/exp_000_data_audit/dsr_manifest.csv.gz \
  --vocab         experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
  --out           <EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/recomputed_full_loso.json

# 单折预览（与 run_phase1.sh 末尾一致）：
python -m src.eval.recompute \
  --preds         <EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/predictions_seed42.jsonl.gz \
  --folds         experiments/exp_001_baseline/loso_15fold.csv \
  --fold          fold_00 \
  --lexicon-id    uaspeech_full_449 \
  --lexicon-words experiments/exp_000_data_audit/dsr_vocab_freq.csv.gz \
  --expect-test-speakers 1 \
  --out           <EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/recomputed_fold00.json
```

**复算结果**：15 折 / 45,744 行，**PASS**；逐折测试说话人、manifest M5 计数（750 或
765）、每系统 11,436 条唯一话语、词表指纹（449 词）全部校验通过；在线指标与复算指标
**Δ = 0**。详见 `prediction_recompute_report.json`。

---

## 8. 异常、负结果与事故记录

| 时间 | 事件 | 影响 | 处置 |
|---|---|---|---|
| 2026-12-14 01:52 | Stage C1 门控首轮 8/10（门控脚本两处 bug） | 未开 C2，空转 | 修正门控并复测 10/10 |
| 2026-12-14 12:48 | B1 选点修复，清除重跑 `fold_00/01\|B1` | 预测行 4,530→3,015 | 已完成并重跑 |
| 2026-12-14 15:55 | 操作员暂停 | `fold_01\|B1` 中断 | 从 step 1841 续跑 |
| 2026-12-16 晚 | 共享根盘写满，快照写入失败 | `fold_08\|B1` 退出 | 原子落盘保住 step 4471；迁移快照目录后续跑 |
| 2026-12-19 10:42 | Phase 1 正常结束 | — | 独立复算 PASS |

- 无 OOM、无 NaN、无跳过折、无缺失单元。
- 逐折 Macro WER 中 `fold_03/09/13` 三折 B2 略逊于 B1（其余 12 折 B2 优于 B1），
  这是 H1 仍成立但 15 折中效应并非逐折全同号的直接体现，已据实披露。

---

## 9. 结论与下一步

- **结论**：H1、H2、H3 在 α=0.05（Holm，m=3）下成立；B3 最佳，B0 最差，排序单调。
- **本次证明了**：冻结协议下三类基线相对零样本与彼此的 Macro Speaker WER 差异、
  独立复算与完整性门控均可复现；预算 历史账本 106.9 GPU·h / 重建修正 110.39 GPU·h。
- **本次没有证明**：跨种子稳定性（Phase 2 未启动）、跨语料迁移、总体推断。
- **下一步**：由授权方评审本回执后决定是否进入 Phase 2（seed 43/44）。本交付为纯 CPU
  打包，**未启动 Phase 2、未占用 GPU**。

---

## 10. 提交清单（自检）

- [x] 规格书 `EXP001_SPEC_v1.3.md` 已在跑前存在并 commit
- [ ] `predictions.jsonl.gz` 入库 —— **按数据最小化要求不入库**（仅仓库外，外部复算）
- [x] `metrics_summary.json` 已入库，可由 `recompute_full_loso` 复算（Δ=0）
- [x] `run.sh` 已入库，为可一键复现的入口（调用 `run_phase1.sh`）
- [x] `receipt.md` 第 4 节每个数字都有 CI / p / Holm 校正
- [x] 分桶结果（第 5 节）完整、无选择性遗漏；每桶给出 n
- [x] 零干扰声明（第 2.1 节）逐条勾选
- [x] `python scripts/guard_commit.py` 通过（0 error）
- [x] 未提交任何音频 / 权重 / 日志 / 逐话语预测 / 真实患者文本 / 逐说话人 WER 明细
