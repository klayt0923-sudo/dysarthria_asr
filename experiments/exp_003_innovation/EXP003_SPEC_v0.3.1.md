# EXP003_SPEC v0.3.1 — D1-S0 冻结 Smoke 模式 + 严格预算门禁 + 验后写 done

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP003` |
| 版本 | **v0.3.1（取代 v0.3；v0.1 / v0.2 / v0.3 文件保留不覆盖）** |
| 状态 | **已批准 CPU 设计 / 入口最小修复；无任何 GPU 训练**（`CUDA_VISIBLE_DEVICES=""`） |
| 基座 | `openai/whisper-small.en`，**冻结**（实例化 241,734,144 参数） |
| 冻结配置 | `exp003_config.yaml`（v0.3.1；唯一配置源，入口校验 SHA256） |
| 入口 | `src/train/run_exp003_d1.py`（v0.3.1，`--mode smoke|d1`） |
| 改动边界 | **只改入口 + 配置 + 规格 + 单测**；`src/models/exp003_adapters.py` 架构与参数完全未动 |

---

## 1. v0.3.1 变更（GPT 复审 S0-1 / S0-2 / S0-3）

### S0-1 独立 D1-S0 Smoke 模式（冻结）

- 仅 `fold_05`、`seed=42`、`V0–V6`（**7 单元**）。
- 每变体：**严格 64 条 train、32 条 val**（按 seed=42 从 fold_05 的 train/val 池确定性抽取；
  `_deterministic_subset`），**4 个 optimizer steps**（64/16=4 steps × 1 epoch），
  **第 2 步与第 4 步验证**（`steps_per_eval=2`，`steps_per_epoch=4`，`max_epochs=1`）。
- `V4` 执行 **1 次真实断点中断与恢复**：第 1 次在 eval #1（step 2）后由 `Interrupted` 中断，
  写 `ckpt.pt`；第 2 次从同一目录 `resume`，完成 step 3–4（`resumed_steps=2`），最终 `final_step=4`、`evaluations=2`。
- 7 单元跑完后**直接退出**（`stops_after_smoke=true`），硬禁止自动进入 `fold_08` 或正式 D1；
  任何把 Smoke 指向其他折（如 `fold_08`）的请求立即 `ProtocolViolation`。
- 冻结常量（config `smoke` 节，入口校验）：`fold_05 / seed 42 / V0–V6 / 64 / 32 / 4 / [2,4] / V4 / 3600 s / stop_after_smoke`。

### S0-1 启动命令（生产，GPU；本轮未执行）

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.train.run_exp003_d1 --mode smoke \
  --model-dir <whisper-small.en 目录> \
  --audio-root <UASpeech 音频根> --audio-root <Control 音频根> \
  --out-dir <d1_run 目录> \
  --out <d1_run 目录>/smoke/d1_s0_report.json
```

退出码：0 全部通过；2 通用异常；3 预算；4 test/Block-2/协议/身份；5 NaN/Inf；6 OOM；7 路由塌缩。

### S0-1 预计资源消耗

- Smoke 在单张 3090 上预计 **5–15 分钟**墙钟（7 单元 × 4 优化步 + step 2/4 两次 32 句验证与贪心解码 + V4 一次中断恢复），**≪ 3600 s 硬上限**。
- Smoke 自身硬上限 **3600 s（1 GPU·h）**，并实时扣减共享 D1 总预算 **162,000 s（45 GPU·h）**。
- 正式 D1（`--mode d1`）自身受 45 GPU·h 共享账本约束（14 单元 = 2 折 × V0–V6）。

### S0-2 严格预算门禁

- 默认总预算硬锁 **45 GPU·h = 162,000 s**；`BudgetLedger` 原子持久化（`d1_budget.json`），
  失败/中断尝试同样计时。
- `BudgetGate`：每次尝试开始时记录 `t0`，在 **train / val / generate / 路由统计 / 单元结束**
  五个阶段都做 `used + elapsed > total` 校验；**单元结束后**（已 `charge`）再做一次
  `used > total` 校验——修复了「最后一个单元超预算仍返回 PASS」的 bug。
- Smoke：本地账本 `smoke/d1_s0_budget.json`（总 3600 s）+ 共享账本 `d1_budget.json`（总 162,000 s）
  双重门禁；每单元 `finally` 同时扣减两个账本（同一 dt）。
- 预算超限 → `BudgetExceeded`，退出码 **3**，该单元不写 `done`。

### S0-3 验后再写 done + 目录隔离

- 每个单元必须先通过以下四项校验，**之后**才写入 done 账本：
  1. 预算：`used <= total`（含单元结束后检查）；
  2. 数值有限：`val_ce_loss` 为有限值（train/val 非有限即 `FloatingPointError`，退出码 5）；
  3. 路由塌缩：`V5` 用 `max_mean_prob >= 0.85`；`V3/V4` 用 `max_expert_load >= 0.85 AND max_mean_prob >= 0.85`
     （**YAML `collapse_rules.sparse` 与代码实现已统一**）；
  4. `best.pt` 恢复：`loaded_best_step == best_step` 且 `best.pt` 存在（`inference_model=best.pt@stepN`）。
- 任何失败单元**严禁**写入 `done`；失败通过 `d1_failure.json` / `d1_s0_failure.json` 原子写出。
- 目录隔离：Smoke 与正式 D1 各自独立的 `checkpoints/`、`done`、`report`、`stage_identity.json`；
  **仅共享累计预算账本 `d1_budget.json`**。

### Smoke 与正式 D1 输出目录结构

```
<out_dir>/
├─ d1_budget.json                  # 共享累计预算账本（D1 总上限 162,000 s）
├─ smoke/                          # D1-S0（独立）
│  ├─ checkpoints/V0 … V6/         # best.pt / ckpt.pt / state.json / identity.json
│  ├─ d1_s0_budget.json            # smoke 本地账本（上限 3,600 s）
│  ├─ d1_s0_done.json              # 验后写入（失败单元不写入）
│  ├─ d1_s0_failure.json           # 仅失败时原子写出
│  ├─ d1_s0_report.json            # 默认报告路径（可由 --out 指定）
│  └─ stage_identity.json          # {"stage":"smoke", config/model sha, seed}
└─ d1/                             # 正式 D1（独立）
   ├─ checkpoints/<fold>_<variant>/
   ├─ d1_done.json
   ├─ d1_failure.json
   ├─ d1_report.json
   └─ stage_identity.json          # {"stage":"d1", ...}
```

## 2. 跨折患者重叠披露（v0.3 更正）

- 15 折 LOSO 每折 28 位说话人：**train 23 / val 4 / test 1**；任意两折的**训练集重叠 18–21 位**
  （均值 18.64/23），并非「22/23」。
- 每折的 **test 说话人**在其余 14 折中：**12 折位于 train、2 折位于 val**（15 折合计 180 次 train / 30 次 val）。
- 每折的 **val 说话人**在其余折中约 **90.9% 位于 train**（736/810）。
- D1 两个开发折的患者：
  - `fold_05` val：**SPK_013（profound）**、**SPK_019（mild）**（对照：SPK_008、SPK_010）
  - `fold_08` val：**SPK_007（severe）**、**SPK_023（moderate）**（对照：SPK_011、SPK_014）
  - `fold_05` 的 4 位 val 说话人全部位于 `fold_08` 的 train；`fold_08` val 的 SPK_007/SPK_011/SPK_014 位于 `fold_05` 的 train；
    **SPK_023 是 `fold_05` 的 test 说话人**（D1 从不以 `test` 角色加载任何数据）。
- 结论：**D1 不是独立重复**；D1 的 4 位 val 患者与训练集存在跨折重叠，且其中 1 位是另一折的 test 说话人。
  所有基于 D1（及后续正式 D1）的结论只作为**内部开发筛选信号**，不做显著性推断。

## 3. 保留的历史披露与隔离

- Block-2 保留录音（28 个 `(spk, B2)` 对）是硬隔离名单：进入 D1/Smoke 的 train/val 立即 `TestAccessError`
  （退出码 4）；`role='test'` 与 `block2_ctest_pbdsr2024` 协议同样被拒绝。
- 历史 Phase 1（EXP001，探索性）结果已用于 EXP003 假设形成；D1/Smoke 不接触任何外层 test 数据。

## 4. 本轮 7 项 CPU 负向单测（全部 PASS，见 `tests/test_exp003_d1_cpu.py`）

1. Smoke 仅允许 `fold_05`，共 7 单元（另验证请求 `fold_08` 即退出码 4）；
2. Smoke 每变体 ≤4 优化步（=4；evals 在 step 2/4；V4 中断于 step 2、恢复 2 步）；
3. 末单元超预算返回退出码 3，且该单元不写入 done；
4. 路由塌缩失败单元不写入 done（退出码 7）；
5. Smoke 完成后正式 D1 仍余 14 个待训单元；
6. Smoke 耗时准确扣减 D1 总预算 162,000 s（共享账本 == smoke 账本 == 报告记为同一 dt）；
7. 禁用录音注入继续返回退出码 4。

## 5. 本轮范围

- 只改：`run_exp003_d1.py`、`exp003_config.yaml`（v0.3.1）、v0.3.1 规格、单测。
- **未改动** `src/models/exp003_adapters.py`（Module A/B 架构与参数）；**未开 GPU**；Phase 2 未启动。
