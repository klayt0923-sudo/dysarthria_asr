# EXP003_SPEC v0.2 — 冻结基座上的结构化适配器（Module A/B）+ D1 开发筛选

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP003` |
| 版本 | **v0.2（取代 v0.1；v0.1 文件保留不覆盖）** |
| 状态 | **已批准 CPU 设计；无任何 GPU 训练**（本轮纯 CPU 修复 + 单测 + D1 入口） |
| 基座 | `openai/whisper-small.en`，**冻结**（实例化 241,734,144 参数 ≈ 243.5M） |
| 协议 | 沿用 `loso_15fold_v1_1`、M5、`dsr-norm-v1.1` |
| 冻结配置 | `experiments/exp_003_innovation/exp003_config.yaml`（**唯一配置源**，`src/train/run_exp003_d1.py` 校验其 SHA256） |
| 入口 | `src/train/run_exp003_d1.py`（复用 `src/train/engine.py`） |
| 前序 | `EXP003_SPEC_v0.1.md`（保留）、`exp003_config_v0.1.yaml`（保留） |

---

## 1. v0.2 相对 v0.1 的六处修复（GPT 审计 Blockers）

| # | 修复 | 落点 |
|---|---|---|
| B1 | **Module B 输入**：`acoustic_state_from_mel()` 直接使用 Whisper 归一化 log-Mel，**删除 `clamp_min(1e-6)` 与 `torch.log`**；频带统计量直接在归一化 log-Mel 上计算。单测加入真实 `WhisperFeatureExtractor` 输出与显式含负值张量 | `src/models/exp003_adapters.py`、`tests/test_exp003_cpu.py` |
| B2 | **Module A 口径**：改为"**不引入 utterance-level RMS normalization，允许学习时频特征幅值调制**"，不再宣称"保留原始响度" | 本规格 §4.1、`exp003_adapters.py` |
| B3 | **Module B 口径**：统一表述为 **Top-2 sparse activation / sparse gating（4 选 2）**，**不宣称计算稀疏或 FLOPs 降低**（所有专家 matmul 仍被评估后按门控掩码） | §4.2、`exp003_adapters.py` |
| B4 | **Top-2 负载均衡**：用 Top-2 Router 实际分布测均衡；Top-2 均衡值 = 1.0，双专家集中上限 ≈ **2.0**（Top-2 不可能塌缩到单一专家），移除 Top-1 假设 | §4.2、`load_balance_loss()`、单测 |
| B5 | **声学画像 4 kHz 分界**：按 Whisper 80-bin Mel filterbank 真实中心频率计算精确 4 kHz 分界 bin（**首个 ≥4 kHz 的 bin = 62**；末低 bin 中心 3858.29 Hz，首高 bin 中心 4008.70 Hz），在 `fold_00` train 重算更新 `dev_acoustic_profile.json` | `src/audits/exp003_acoustic_profile.py`、画像 JSON |
| B6 | **完整 D1 入口与冻结配置**：新增 `run_exp003_d1.py`（唯一配置源 + SHA256；0.5-epoch 断点；`best.pt` 强制恢复；`max_new_tokens=64`；非空梯度累积；fp32 验证；C0-4 诊断；NaN/OOM/塌缩/超预算中止；test 与 Block-2 零接触硬门禁） | `src/train/run_exp003_d1.py` |
| V6 | **新增 V6 消融**：`V0 B2 LoRA + Module A`，可训练参数 **1,795,224（0.742%）**；保留 V2（Mod A only，25,752） | §2、`exp003_adapters.py`、单测 |

---

## 2. 消融矩阵（config 中锁定）

| 变体 | 组成 | 可训练参数 | 占比 |
|---|---|---|---|
| `V0` | EXP001 `B2` 同构 LoRA：`r=16, α=32, dropout=0.05, targets=[q_proj, v_proj]` | 1,769,472 | 0.732% |
| `V1` | 宽容量控制：`r=8` 全投影 + FFN（`q,k,v,out,fc1,fc2`） | 3,244,032 | 1.342% |
| `V2` | 仅 Module A | 25,752 | 0.011% |
| `V3` | 仅 Module B（4 专家 Top-2 稀疏激活） | 3,540,356 | 1.465% |
| `V4` | Module A + Module B | **3,566,108** | **1.475%**（≤ 4.87M ✅） |
| `V5` | Module A + Module B，**dense router**（4 专家全激活） | 3,566,108 | 1.475% |
| `V6` | `V0 B2 LoRA + Module A` | **1,795,224** | **0.742%** |
| `REF` | EXP001 `B3` 全参微调参照 | 241,734,144 | 100% |

所有变体第 0 步与冻结基座逐位等价（`max|Δlogit| == 0.0`）。

## 3. 模块定义（v0.2 口径）

### 3.1 Module A — `PathologicalTFResidualAdapter`

- 挂载在 Log-Mel 前端 `(B, 80, T)`，输入输出同形状。
- `(频带, 时间带)` 条带乘 `1 + g`（`g` 零初始化）；旁路 `conv1→GELU→conv2` 残差，
  `conv2` 权重/偏置零初始化 → 第 0 步输出与输入逐位相同。
- **不引入 utterance-level RMS normalization；允许学习时频特征幅值调制**（频带增益与
  残差分支会改变幅值，不再作"保留响度"的宣称）。

### 3.2 Module B — `AcousticStateSparseExpertAdapter`

- **输入**：Whisper 归一化 log-Mel（本已是对数量级，可含负值）直接算 `(B, 17)` 状态：
  8 频带均值、8 频带标准差、高低频均值差。**不取 log、不 clamp**；detach，无标签、无
  跨样本统计。
- **路由**：`Linear(17→64)→GELU→Linear(64→4)`，**Top-2 sparse activation（4 选 2）**；
  V5 为 dense（4 专家全激活）。
- **专家**：每个注意力 `q_proj`/`v_proj` 挂 4 个 LoRA 专家（`r=8, α=16`，`B` 零初始化）。
- **语义边界**：这是**激活稀疏 / sparse gating**；所有专家 matmul 仍被计算并按门控掩码，
  **不宣称计算稀疏或 FLOPs 降低**。
- **负载均衡 Loss**：Switch 式 `E · Σ_e f_e · P_e`，`f_e` 归一化到 Σf=1。
  Top-2（E=4）下：均衡 = **1.0**；所有 token 集中到同 2 个专家 = **2.0（上限）**；
  Top-2 不能塌缩到单一专家（选中必须为 2 个不同专家）。`max_load/mean_load ≤ 2`。

## 4. 锁定训练配置（config `training` / `loss`）

| 项 | 值 |
|---|---|
| 优化器 | `AdamW(weight_decay=0.01, betas=(0.9, 0.999))` |
| 学习率 | `1e-4` |
| 精度 | **bf16 autocast + fp32 主权重**；验证 fp32 |
| batch | `micro_batch=4, grad_accum=4`（有效 16）；仅非空 micro-batch，按实际非空数缩放 |
| 调度 | Cosine + **10% warmup** |
| 梯度裁剪 | `max_grad_norm=1.0` |
| 轮数 | `max_epochs=10` |
| 评估 / 早停 | 每 **0.5 epoch**；`patience=4`（次评估） |
| 解码 | greedy `max_new_tokens=64` |
| 断点 | 0.5-epoch `ckpt.pt`（原子）；**`best.pt` 强制恢复**（`loaded_best_step == best_step`） |
| **Loss** | `L_total = L_ce + 0.01 * L_bal`；**V3/V4 启用**，其余 `lambda_bal=0` |
| **选点 / 早停** | **仅用纯验证集 `val_ce_loss`**（C0-4 诊断仅作诊断，不参与选点） |

## 5. D1 — 内部开发筛选（本规格的执行范围）

- **固定 2 个开发折**：`fold_05`、`fold_08`（`seed=42`；规则：仅查看各折 **val** 说话人的
  严重程度元数据，选 2 折使 4 位 val 患者覆盖**最广严重程度**；seed=42 破平）。
  - `fold_05` val 患者：**profound + mild**
  - `fold_08` val 患者：**severe + moderate**
  - 4 位 val 患者恰好覆盖 mild / moderate / severe / profound 四个等级。
- **变体**：`V0`–`V6`（7 个）；**D1 预算上限 45 GPU·h**。
- **数据边界（硬隔离）**：
  - 只允许 `train` / `val` 角色；`role_ids(..., "test")` **抛 `TestAccessError`**；
  - 外层 test 集与 Block-2 `canonical_155` **零接触**（`guard_protocol` 拒绝
    `block2_ctest_pbdsr2024`；`run_exp003_d1.py` 不构造 test id）；
  - `assert_no_test_leak` 对每个 id 列表复核该折 test 说话人。
- **筛选规则**（主）：2 折 **val 患者 Macro WER** + **`val_ce_loss`**；
  **辅**：对照说话人 Macro WER、路由熵、`max_expert_load`（防塌缩）。
- **中止条件**：NaN loss（Engine 抛 `FloatingPointError`）、OOM、路由器塌缩
  （`max_expert_load ≥ 0.85`）、超出 45 GPU·h（`BudgetExceeded`）、任何对 test/Block-2 的
  访问（`TestAccessError`）。
- **披露**：EXP001 Phase 1（探索性）的 15 折结果已用于本假设形成；D1 不使用也未查看任何
  外层测试数据。

## 6. 声学画像 v0.2（`dev_acoustic_profile.json`，`fold_00` **train** 23 人 / 17,571 句）

- 4 kHz 分界采用 Whisper 80-bin Mel 真实中心频率：**首个高 bin 索引 = 62**（62 个低 bin，
  18 个高 bin）；末低 bin 中心 **3858.29 Hz**，首高 bin 中心 **4008.70 Hz**。
- 桶（n_speakers / n_utterances）：control 11 / 8,415；mild 5 / 3,825；moderate 1 / 765；
  severe 3 / 2,295；profound 3 / 2,271。
- 仅描述性证据，**不先验断言"抑制噪声"**；无逐人明细、无 val/test 说话人。

## 7. 本轮范围

- 只做：v0.2 修复、D1 入口与冻结配置、CPU 单测（含 V0–V6 CPU E2E：前向/Loss/best.pt/
  续训/test 访问报错）。
- **不做**：任何 GPU 训练、任何外层测试评估、Block-2 数据、Phase 2。
