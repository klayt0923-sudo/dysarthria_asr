# EXP001_SPEC v1.3 — Gate C 完整训练规格（冻结）

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 版本 | **v1.3（取代 v1.2）** — 本版冻结 **Gate C** 的训练超参与统计规程 |
| 状态 | Gate C **已装配、未开跑**：等待 GPT 签发授权 |
| 前序 | v1.2（Gate A 冻结）、Gate B 标准化 Smoke（`b602d80`） |
| 本轮性质 | **纯 CPU 预装配**（`CUDA_VISIBLE_DEVICES=""`），未启动任何训练 |

> v1.0 / v1.1 / v1.2 均已作废（文件头带 `SUPERSEDED`）。**本文件是唯一有效规格。**
> 与本版无关的 Gate A 结论（数据审计、切分、归一化器、指标定义）沿用 v1.2，不再重复。

---

## 1. 本轮补充冻结的内容

| # | 内容 | 落点 |
|---|---|---|
| C1 | Gate C 全部训练超参 | §3 |
| C2 | 执行分期（Phase 1 = seed 42） | §4 |
| C3 | 统计规程（Holm-Bonferroni + LOSO 假设局限） | §5 |
| C4 | 折级断点续训与幂等预测 | §6 |
| C5 | **预算预警：本配置远超 Smoke 外推** | **§7（需授权方裁决）** |

---

## 2. 协议（不变，复述）

`loso_15fold_v1_1`：15 折，每折留出 1 位**未见**患者为测试；严格 M5 单通道；
**无 RMS 归一化、无增强**；`dsr-norm-v1.1`；主终点 **Macro Speaker WER**，次终点 Macro Speaker CER。

基线：`B0` 零样本 ｜ `B1` Control-only LoRA ｜ `B2` Mixed LoRA ｜ `B3` Mixed 全参微调。
`B1` 的验证与选点**严格只用 2 位对照**；`B2` 用 2 患者 + 2 对照，并同步记录 `B2_ctrl_val_diag`。

---

## 3. 训练超参（冻结，机器可读镜像：`gate_c/config_phase1.json`）

| 项 | 值 |
|---|---|
| 优化器 | AdamW（`weight_decay=0.01`, `betas=(0.9, 0.999)`） |
| 学习率 | `B1/B2` **1e-4**（LoRA）｜`B3` **1e-5**（全参） |
| LoRA | `r=16, alpha=32, dropout=0.05, target_modules=["q_proj","v_proj"]` |
| 有效 batch | **16**（`per_device=4 × grad_accum=4`） |
| 精度 | `bf16` |
| 调度 | Cosine + **10 % warmup** |
| 梯度裁剪 | `max_grad_norm = 1.0` |
| 最大轮数 | **10 epochs** |
| 验证频率 | 每 **0.5 epoch** 一次 ⇒ 2 次/epoch |
| Early stopping | `patience = 4` **次评估**（不是 epoch） |
| 解码 | greedy，`max_new_tokens=16`，**不传** `language`/`task` |

**推导值**（`n_train = 17,571`）：`steps_per_epoch = ceil(17571/16) = 1099`；
`total_steps = 10,990`；`warmup_steps = 1,099`；`steps_per_eval = 549`；`max_evaluations = 20`。
全部由 `src/train/run_loso_exp001.py::plan_steps()` 计算，并由 dry-run 单测锁定。

---

## 4. 执行分期

| 阶段 | 内容 | 状态 |
|---|---|---|
| **Phase 1** | `seed=42`，15 折 × `B0–B3` | 已装配，待授权 |
| Phase 2 | 扩展 `seed=43`、`44` | 待 Phase 1 回执后决定 |

Phase 1 完整跑完后才可提交 Gate C 回执；中途结果不得对外表述为实验结论。

---

## 5. 统计规程

### 5.1 主对比族（3 个假设，施加 Holm-Bonferroni）

| ID | 对比 | 主终点 |
|---|---|---|
| H1 | `B2` vs `B1` | Macro Speaker WER |
| H2 | `B3` vs `B2` | Macro Speaker WER |
| H3 | `B2` vs `B0` | Macro Speaker WER |

> 编号说明（交付包）：本包按授权方要求统一以 **H3** 指代 `B2` vs `B0`（`H1: B2−B1`、
> `H2: B3−B2`、`H3: B2−B0`）；仅统一编号，不改假设与终点。

- 每项给出**配对 Speaker Bootstrap 95% CI**（B=10,000，seed=2000）与
  **精确符号翻转置换检验**（2¹⁵ = 32,768 全枚举，双侧精确 p）。
- 三项 p 值按 **Holm-Bonferroni** 依次校正：排序后第 k 小的 p 与 `α/(m−k+1)` 比较（`m=3`, `α=0.05`）。
- 校正前后 p 值**同时报告**，并明确标注哪一项是校正后判定。

### 5.2 LOSO 折间重叠的假设局限（必须写入回执）

15 折的训练集**高度重叠**（相邻折共享 22/23 位说话人）。因此：

1. 置换检验假设的「可交换性」在**折层面并不严格成立**——折不是独立重复；
2. 该 p 值应理解为**对「15 位患者间效应一致性」的检验**，而非对「无限总体」的推断；
3. 因此**主结论以 CI 与效应量为主**，p 值仅作辅助，且必须在回执中声明上述局限；
4. 不得把 15 折当作 15 个独立样本来提高显著性。

### 5.3 禁止事项

- 禁止在 Gate C 中输出未校正的单项 p 并称「显著」；
- 禁止用 Macro 与 Pooled 互换；
- 禁止只报最优种子。

---

## 6. 断点续训与幂等

| 机制 | 实现 |
|---|---|
| 完成单元 | `(fold_id, system, seed)` |
| 状态账本 | `<EXTERNAL>/exp001_gate_c/progress_state.json`，每次完成**原子替换**（`os.replace`） |
| 预测落盘 | `<EXTERNAL>/exp001_gate_c/predictions_seed42.jsonl.gz`，**幂等键 = (system, seed, fold_id, utt_id)** |
| 崩溃语义 | 任意时刻崩溃最多重跑一个单元；重跑覆盖而非追加，不会产生重复行 |
| 进度可视 | 每完成一个单元打印 fold × system 完成矩阵 |
| 磁盘 | 预测与适配器均在仓库外；临时 checkpoint 在评测后清理 |

> 幂等键**包含 `fold_id`**：LOSO 下测试话语本已按折唯一，但依赖这一巧合会让将来改切分或做子集时静默出错。

---

## 7. 预算预警（**授权方需裁决**）

Smoke 的外推（12.38 GPU·h）假设**只在数据上过一遍**。§3 的冻结配置却包含
**最多 10 个 epoch**，且**每 0.5 epoch 在完整 3,060 条验证集上评估一次**。两者相差一个量级：

| 成本项 | 单折·单系统 | 依据 |
|---|---|---|
| 训练 1 epoch（LoRA） | ≈ 0.12 h | 1099 step × 4 micro-batch × ≈0.10 s |
| 训练 1 epoch（B3 全参） | ≈ 0.24 h | micro-batch ≈0.20 s（Gate B 实测 0.202 s） |
| 验证 1 次（全量 3,060 条） | ≈ 0.072 h | 0.085 s/条（Gate B 实测） |

| 情景 | 单折 3 个训练臂 | 15 折 Phase 1 |
|---|---|---|
| 早停于 4 epochs（8 次评估） | ≈ 3.7 h | **≈ 56 GPU·h** |
| 跑满 10 epochs（20 次评估） | ≈ 9.2 h | **≈ 138 GPU·h** |

**即 Gate C Phase 1 预计 56–138 GPU·h，而非 12 h。** 三项种子的 Phase 2 将再乘以约 2。

**验证开销占典型情景的约 40 %**（15 折 × 3 臂 × 8 次 × 0.072 h ≈ 26 h）。

**可选缓解（需授权方选择，本版不做任何单方面修改）**：

1. 验证集固定抽样 512 条（≈0.012 h/次）→ 典型情景降至 **≈ 34 GPU·h**；
2. 验证频率由 0.5 epoch 降为 1.0 epoch → 再省一半验证开销；
3. 最大轮数由 10 降为 5。

> 一旦 Gate C 开跑，这些参数即成为预登记的一部分，**中途更改会使已完成的折不可比**。
> 因此建议在授权签发时一并确定。

---

## 8. 纯 CPU 预装配验收

| 项 | 结果 |
|---|---|
| `dryrun_unit_tests.json` | **46/46 通过**（无 torch、无模型、无 GPU） |
| LR 曲线 | `step1 = 1/1099 ≈ 0.00091` → `warmup 末 = 1.0` → `中点 = 0.5868` → `末步 = 0.0` |
| 有效 batch / 步数 | 16 / 1099 / 10,990 / 549 / 20，与手算一致 |
| 续训跳过 | 已完成单元跳过、不同 system / seed 不跳过、状态文件原子往返 |
| 幂等合并 | 内存与磁盘双重验证，重跑不产生重复行，无残留 `.tmp` |
| 配置拒绝项 | 非 cosine / 非 AdamW / 非 M5 / RMS / 增强 / 错词表 均被拒 |

---

## 9. 产物

| 文件 | 用途 |
|---|---|
| `gate_c/config_phase1.json` | 冻结超参的机器可读镜像 |
| `gate_c/run_phase1.sh` | Phase 1 启动器（锁 GPU 1、忙卡拒跑、外部落盘） |
| `gate_c/dryrun_unit_tests.json` | 46 项纯 CPU 验证 |
| `src/train/run_loso_exp001.py` | 断点续训训练器 + 纯函数（可 CPU 单测） |
| `src/train/dryrun_selftest.py` | 上述单测的实现 |

---

## 10. 预登记声明

- [x] 超参与统计规程在看到任何 Gate C 结果之前冻结。
- [x] 主对比族与多重比较校正方法写死。
- [x] 续训与幂等规则写死（`fold_id` 入键）。
- [x] LOSO 折间重叠的统计局限已声明。
- [ ] **待裁决**：§7 的预算档位（是否采用验证子集 / 降低验证频率 / 降低最大轮数）。
- [ ] 待授权：Gate C 开跑许可。

执行人（DSH）：`DSH`　日期：Gate C 预装配轮次
