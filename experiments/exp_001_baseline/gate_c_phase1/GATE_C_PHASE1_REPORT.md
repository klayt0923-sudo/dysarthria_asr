# EXP001 Gate C · Phase 1 报告（seed 42，15 折 LOSO，B0–B3）

> **STATUS: EXECUTION COMPLETE — SCIENTIFIC ACCEPTANCE HOLD (EXPLORATORY)**
>
> Phase 1 的 60/60 单元与独立复算已完成；但按 EXP001 v1.4 审计，本归档仅作**探索性证据**
> 使用（历史运行的测试推理使用了末步而非最优步权重、config_phase1.json 的
> max_new_tokens 曾与 YAML 不一致、两处跨会话 GPU·h 已修正为 110.39）。修复见
> experiments/exp_001_baseline/EXP001_SPEC_v1.4.md；Phase 2 暂缓。

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 协议 | `loso_15fold_v1_1` |
| 阶段 | Gate C · Phase 1（`seed=42`，15 折 × B0–B3 = 60 个单元） |
| 授权 | `DSR-EXP001-GATEC-P1-B602D80-GPU1-SEED42` |
| 运行代码 commit | `a4364b5`（含 `c7e77d2` B1 选点修复、`ba04e1e` 验证去重与 Stage C1 门控修复） |
| 规格书 | `experiments/exp_001_baseline/EXP001_SPEC_v1.3.md`（本目录同送） |
| 冻结配置 | `gate_c_config.yaml`（本目录同送，与 `gate_c/config_phase1.json` 一致） |
| 状态 | **Phase 1 完成：60/60 单元；独立复算 PASS；Stage C1 门控 10/10 PASS** |
| 运行区间 | `2026-12-13T17:57:17+08:00` → `2026-12-19T10:42:27+08:00` |
| GPU | 1 × NVIDIA GeForce RTX 3090（物理 GPU 1，`CUDA_VISIBLE_DEVICES=1`） |
| 预算 | **106.9 GPU·h**（B0 0.5 / B1 28.2 / B2 53.1 / B3 25.2） |

---

## 0. 一句话结论

在 UASpeech 15 折 LOSO（seed 42，M5 通道）上，Macro Speaker WER 从 B0 的 **1.1768** 降到
B1 **0.7858**、B2 **0.5652**、B3 **0.3906**；三项主假设 `H1: B2−B1 = −0.2206`
（95% CI [−0.3241, −0.1274]）、`H2: B3−B2 = −0.1745`（[−0.2196, −0.1306]）、
`H3: B2−B0 = −0.6117`（[−0.8164, −0.4452]）在精确符号翻转检验下 **p ≤ 6.71e-04，
Holm 校正后均 < 0.001**。

**判定**：按 SPEC v1.3 §5，三项主假设在 α=0.05（Holm，m=3）下成立；效应方向与 CI
一致。按 §5.2，p 值解读为**「15 位测试患者间效应一致性」**，不是总体推断；主结论以
CI 与效应量为主。

---

## 1. 协议与冻结配置（摘要）

- `loso_15fold_v1_1`：15 折，每折留出 1 位未见患者为测试；M5 单通道；**无 RMS 归一化、
  无增强**；`dsr-norm-v1.1`；主终点 **Macro Speaker WER**，次终点 Macro Speaker CER，
  诊断终点 closed-lexicon word accuracy。
- 基线：`B0` 零样本 ｜ `B1` Control-only LoRA ｜ `B2` Mixed LoRA ｜ `B3` Mixed 全参微调。
- 超参：AdamW（`wd=0.01`，`betas=(0.9, 0.999)`），`lr=1e-4`（B1/B2）/`1e-5`（B3）；
  LoRA `r=16, alpha=32, dropout=0.05, targets=[q_proj, v_proj]`；有效 batch 16
  （4×4）；**bf16 训练**；Cosine + 10% warmup；`max_grad_norm=1.0`；`max_epochs=10`；
  每 **0.5 epoch** 验证；`early_stopping_patience=4`（次评估）；greedy 解码
  `max_new_tokens=16`，**不传** `language`/`task`；闭集解码 `prefix_tree_closed_v1`
  基于 `uaspeech_full_449`。
- **选点**：`B1` 用 **2 位对照说话人（1,530 句）** 的混合验证 Loss；
  `B2`/`B3` 用 2 患者 + 2 对照（3,060 句）的混合验证 Loss。
- 统计：配对 speaker bootstrap（B=10,000，seed=2000）给 CI；精确符号翻转置换
  （2¹⁵=32,768，双侧）给 p；三项按 Holm-Bonferroni（m=3，α=0.05）校正。

## 2. 执行

- 启动器 `run_phase1.sh` 分两段：**Stage C1** = `fold_00` 四臂 → `scripts/gate_c1_fold00_checks.py`
  十项 fail-closed 门控 → **Stage C2** = `fold_01`–`fold_14`。
- 账本 `progress_state.json` 每完成一个 `(fold, system, seed)` 原子更新；重跑自动跳过
  已完成单元。快照 `<ckpt_root>/<fold>/<system>/ckpt.pt` 每 0.5 epoch
  `torch.save` 临时文件 + `os.replace` 原子替换。
- 运行期间发生并已记录的事件：

| 时间 | 事件 | 处置 |
|---|---|---|
| 2026-12-14 01:52 | Stage C1 门控首次 8/10：词表检查把归一化预测与表面形式词表比较；快照检查未考虑完成即剪枝 | 修正门控脚本（两侧 `dsr-norm-v1.1`；改为断言"快照接线已启用"），复测 10/10 |
| 2026-12-14 12:48 | B1 选点修复落地，清除并重跑 `fold_00\|B1`、`fold_01\|B1` | 见 §5 D-1 |
| 2026-12-14 15:55 | 操作员主动暂停 | `fold_01\|B1` 从快照 step 1841 续跑（首次日志 step 1900） |
| 2026-12-16 晚 | 共享根文件系统写满，`fold_08\|B1` 保存快照失败退出 | 原子落盘保住 step 4471 快照；迁 `ckpt_state` 到独立文件系统并改磁盘护栏；从 step 4471 续跑 |
| 2026-12-17 10:25 | 恢复运行 | 账本跳过 33 个已完成单元，续 `fold_08\|B1` |
| 2026-12-19 10:42 | Phase 1 完成，独立复算执行 | 正常退出 |

- 预算：60 单元 ledger 求和 **106.9 GPU·h**（在授权估算 56–138 h 内）。
- 环境：Python 3.9.25 / torch 2.8.0+cu128 / transformers 4.57.6 / peft 0.17.1 / librosa 0.11.0；
  独立 `dsr_venv`，未触碰 `lz_env`、GPU 0 或其它项目。

## 3. 主结果（15 位测试说话人宏平均，seed 42）

| 系统 | Macro Speaker WER | Macro Speaker CER | Pooled WER | Pooled CER | 闭集词准确率 |
|---|---|---|---|---|---|
| B0 零样本 | 1.1768 | 0.6708 | 1.1766 | 0.6702 | 42.17%（4,822/11,436） |
| B1 Control-only LoRA | 0.7858 | 0.5057 | 0.7854 | 0.5053 | 48.80%（5,581/11,436） |
| B2 Mixed LoRA | 0.5652 | 0.4279 | 0.5646 | 0.4273 | 53.18%（6,082/11,436） |
| B3 Mixed 全参 | **0.3906** | **0.3424** | **0.3899** | **0.3417** | **62.44%（7,141/11,436）** |

闭集解码词表 `uaspeech_full_449`（指纹匹配），越界/空假设均为 0。全部 15 折 × 4 臂
共 45,744 行预测，由独立复算逐折校验（§6）。

### 3.1 主假设（Macro Speaker WER，配对 speaker 差：候选 − 参照）

| 假设 | 对比 | Δ | 95% CI（bootstrap, B=10,000, seed=2000） | 精确 p（2¹⁵ 枚举） | Holm 校正 p（m=3） | 判定 |
|---|---|---|---|---|---|---|
| **H1** | B2 − B1 | −0.2206 | [−0.3241, −0.1274] | 22/32768 = 0.000671 | 0.000671 | 成立 |
| **H2** | B3 − B2 | −0.1745 | [−0.2196, −0.1306] | 2/32768 = 6.10e-05 | 0.000183 | 成立 |
| **H3** | B2 − B0 | −0.6117 | [−0.8164, −0.4452] | 2/32768 = 6.10e-05 | 0.000183 | 成立 |

> 依据 SPEC §5.3：未校正单项 p 不称「显著」；此处同时给出校正前/后值。
> 依据 SPEC §5.2：15 折训练集共享 22/23 说话人，p 值检验"15 位患者间效应一致性"，
> 不是对总体推断；主结论以 CI 与效应量为主。
> **编号说明**：本交付包统一以 `H3` 指代 `B2` vs `B0`（`H1: B2−B1`、`H2: B3−B2`、
> `H3: B2−B0`）；与 SPEC v1.3 §5.1 的第 3 项等价，仅编号统一，假设与终点未变。

## 4. 分桶结果（聚合，n = 桶内测试说话人数）

> 逐折 / 逐说话人 WER 明细与逐话语预测按数据最小化要求**不公开**（见 §7）。

### 4.1 严重程度（`severity_analysis.json`）

| 严重程度 | n（说话人） | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| mild | 5 | 3,825 | 0.4592 | 0.1946 | 0.1770 | 0.0652 |
| moderate | 3 | 2,280 | 1.1957 | 0.7259 | 0.5146 | 0.2715 |
| severe | 3 | 2,295 | 1.5675 | 1.0647 | 0.7232 | 0.4373 |
| profound | 4 | 3,036 | 1.7667 | 1.3604 | 0.9699 | 0.8519 |

（表内为各桶 Macro Speaker WER；15 位测试说话人全部为 dysarthric，无 control 测试说话人。）

### 4.2 提示词类型（`prompt_kind_analysis.json`，n 均为 15 位说话人）

| 类型 | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|
| letter | 1,170 | 1.1506 | 0.8576 | 0.5630 | 0.3062 |
| digit | 450 | 0.7356 | 0.5600 | 0.4889 | 0.4111 |
| common_word | 4,495 | 0.8273 | 0.5605 | 0.4376 | 0.3906 |
| uncommon_word | 4,489 | 1.6017 | 1.0252 | 0.7140 | 0.4181 |
| command_word | 832 | 1.0128 | 0.7080 | 0.4850 | 0.3522 |

### 4.3 词长（`word_length_analysis.json`，n 均为 15 位说话人）

| 词长（归一化字符） | 话语数 | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|
| 1–3 | 2,722 | 0.7838 | 0.5292 | 0.4249 | 0.3703 |
| 4–6 | 5,349 | 1.0231 | 0.7235 | 0.5442 | 0.3931 |
| 7–9 | 2,225 | 1.5520 | 0.9747 | 0.6750 | 0.3943 |
| 10+ | 1,140 | 2.0786 | 1.3060 | 0.7761 | 0.4188 |

分桶结论（描述性）：系统排序在全部 13 个桶中都是 B0 > B1 > B2 > B3；WER 随
严重程度与词长单调上升；`uncommon_word` 是难度最高的提示类型。桶内 n 很小
（severity 桶 3–5 人），分桶数字只作定位用，不作推断。

## 5. 偏差披露（D-1 / D-2）

### D-1 — B1 选点口径（已修复并重跑）

- **偏差**：最初实现对所有系统都用混合验证 Loss（2 患者 + 2 对照）判 best/patience，
  与 SPEC v1.3 §2「B1 的验证与选点严格只用 2 位对照」不符；`selected_by` 却写
  `control-only validation (B1)`。
- **处置**（2026-12-14，授权方裁决 option B）：`val_ids` 在**前向前**收窄到对照队列
  （1,530 句）；从账本与预测中清除 `fold_00|B1|42`、`fold_01|B1|42` 并从头重跑
  （预测 4,530 → 3,015 行；快照按完成清理策略已不存在）。
- **影响**：`fold_00|B1` 从混合口径的 4.5 epoch / best 1.7311 变为纯对照口径的
  9.0 epoch / best **0.0671**——选点口径实质性改变了 B1 模型。修复后 15 折 B1 全部
  零患者验证泄漏，`selected_by` 字面成立。
- **证据**：commit `c7e77d2`；`GATE_C_DEVIATIONS.md` D-1（历史记录）。

### D-2 — 验证去重（零数值变化的纯去重）

- **变更**：原 `evaluate()` 先对 3,060 句混合验证集前向，再对每个对照说话人单独前向
  （重复 2×765 句）。`evaluate_validation()` 每条验证句只前向一次，对照那次前向同时
  供给混合指标与 C0-4：**每次评估 4,590 → 3,060 次前向（−33%）**。
- **等价性**（`scripts/ab_validation.py`，A/B 对 `d80b004` 旧代码路径、同一权重
  `fold_00|B2|42 @ step 2745`、同 3,060 句、同特征缓存、GPU 全量）：

| 量 | 旧 | 新 | 差 |
|---|---|---|---|
| 前向次数 | 4,590 | 3,060 | −33% |
| 混合验证 Loss | 1.2264911939831566 | 1.2264912042335574 | **1.03e-08** |
| 对照说话人 Loss（2 人） | — | — | **0.0** |
| 对照 WER / 生成假设 | — | — | **逐位/逐条相同** |
| C0-4 加权 Loss | — | — | **0.0** |

  唯一变化是混合 Loss 末位（同一 token 加权均值按说话人重结合）。**评估保持 fp32**，
  未引入 bf16 评估。`fold_00` 全程在去重前路径上，`fold_01`–`fold_14` 在去重后路径。

### 其它已记录事项（非规格偏差）

- Stage C1 门控首轮 8/10 的两个失败均为门控脚本 bug（词表归一化、快照剪枝），修复后
  在真实产物上复测 10/10；训练本身未受影响。
- 共享根盘写满导致 `fold_08|B1` 快照写入失败退出；原子替换保住前一份 `ckpt.pt`
  （step 4471），恢复后从该快照续跑，**未重跑已完成单元、无数据丢失**。

## 6. 独立复算与完整性

- `python -m src.eval.recompute_full_loso` 对 15 折 / 45,744 行做 fail-closed 复算：
  **PASS**；逐折测试说话人、manifest M5 计数（每折 750 或 765）、每系统唯一话语数
  11,436、词表指纹全部校验通过；在线指标与复算指标 **Δ = 0**（见
  `prediction_recompute_report.json`）。
- Stage C1 十项门控 **10/10**（账本四臂、预测行、字段、词表、快照接线、训练轮次、
  C0-4、唯一键）。
- 快照：45/45 训练单元 `ckpt_used=true`；2 次单元内续跑（`fold_01|B1` step 1841、
  `fold_08|B1` step 4471）；79 次 `[resume] skip`；47 次完成清理（含 2 个被清除重跑
  单元的旧快照）。见 `checkpoint_integrity_summary.json`。

## 7. 数据最小化声明

本目录仅保留**聚合与分桶统计**：不包含逐话语预测、真实患者文本样例、逐说话人 WER
明细。预测文件、音频、权重、日志与中间快照均在仓库外
（`<EXTERNAL_DSR_WORK_DIR>/exp001_gate_c_phase1/`）。分桶 JSON 的每个桶都给出
`n`（该桶测试说话人数）与 `n_utterances`。独立复算所需的预测文件不随仓库分发，
由持有者按 `run.sh` / `RUN_REGISTRY` 外部复现。

## 8. 结论边界与下一步

- **已证明**：在冻结协议与超参下，三者相对参照的 Macro Speaker WER 均一致改善
  （H1/H2/H3 在 Holm 校正后成立）；独立复算与完整性门控全部通过；预算 106.9 GPU·h。
- **未证明**：跨种子稳定性（Phase 2，seed 43/44 未启动）；跨语料迁移；总体推断。
- **下一步**：按 SPEC v1.3 §4，Phase 2 需 Phase 1 回执评审后决定；本报告不启动任何
  后续计算。

## 9. 交付物（16 件）

`EXP001_SPEC_v1.3.md`、`gate_c_config.yaml`、`GATE_C_PHASE1_REPORT.md`、`run_registry.json`、
`fold_completion_summary.json`、`metrics_summary.json`、`severity_analysis.json`、
`prompt_kind_analysis.json`、`word_length_analysis.json`、`paired_bootstrap_ci.json`、
`permutation_holm_results.json`、`prediction_recompute_report.json`、`resource_summary.json`、
`checkpoint_integrity_summary.json`、`receipt.md`、`run.sh`。
