# EXP003_SPEC v0.1 — 冻结基座上的结构化适配器（Module A + Module B）预登记

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP003` |
| 版本 | **v0.1（首版）** — 设计预登记 |
| 状态 | **已批准 CPU 设计；无任何 GPU 训练**（本轮为纯 CPU 设计 + 单测） |
| 基座 | `openai/whisper-small.en`，**冻结**（实例化 241,734,144 参数，规格称 ~243.5M） |
| 协议 | 沿用 `loso_15fold_v1_1`、M5、`dsr-norm-v1.1`、15 折 LOSO（不新造切分） |
| 镜像配置 | `experiments/exp_003_innovation/exp003_config.yaml` |
| 代码 | `src/models/exp003_adapters.py`、`tests/test_exp003_cpu.py` |

---

## 0. 一句话目标

在**冻结 Whisper-small.en** 上只训练极小的结构化适配器（≤ 4.87M，≤ 2.0%）：模块 A
在 Log-Mel 前端做时频残差调制（保留响度），模块 B 依据**仅来自音频的声学状态**自动
路由 Top-k 稀疏 LoRA 专家（推理绝不使用严重程度标签），并与容量控制组比较。

## 1. 假设形成与披露（D1）

- EXP001 Phase 1 的 15 折结果（探索性，见 `gate_c_phase1/` 的探索性归档）显示：
  B0→B1→B2→B3 单调改善，且严重程度/词长桶间差距大。**EXP001 的 15 折结果已用于本
  假设形成**，本轮如实披露。
- 由此追问：冻结基座是否能在**不改 243M 权重**的前提下，用极少量可训练参数同时
  缓解（a）前端时频失真、（b）不同声学状态下单一 LoRA 的容量冲突。
- `dev_acoustic_profile.json` 仅用 `fold_00` 的 **train** 说话人计算（无 val/test
  说话人），提供描述性依据；**不先验断言"抑制噪声"**。

## 2. D1 — 内部开发筛选边界（硬约束）

1. 只允许使用各折的 **train / val** 说话人；**外层 test 说话人零接触**。
2. Block-2 `canonical_155` 切分**冻结前不碰**；不引用 Block-2 数据。
3. 开发期任何筛选（模块取舍、超参）都只基于 train/val；最终 15 折外层评估须在新的
   授权冻结后才可开始（本轮不做）。
4. 所有模块的推理接口**不得接受严重程度标签**（测试断言 `forward` 签名无 label 参数）。

## 3. 消融矩阵（config 中锁定）

| 变体 | 组成 | 目的 |
|---|---|---|
| `V0` | 与 EXP001 `B2` 同构 LoRA：`r=16, α=32, dropout=0.05, targets=[q_proj, v_proj]` | 基座对照 |
| `V1` | 宽容量控制：`r=8` 全投影 + FFN（`q,k,v,out,fc1,fc2`） | 同量级容量对照 |
| `V2` | 仅 Module A | 前端时频残差单独作用 |
| `V3` | 仅 Module B | 稀疏专家单独作用 |
| `V4` | Module A + Module B | 完整模型（参数预算 ≤ 4.87M） |
| `V5` | Module A + Module B，**dense router**（全部专家激活） | Sparse vs Dense 路由对照 |
| `REF` | EXP001 `B3` 全参微调 | 参照上界（不受预算约束） |

## 4. 模块定义

### 4.1 Module A — `PathologicalTFResidualAdapter`

- 挂载在 Log-Mel 前端 `(B, 80, T)`，输入输出同形状。
- 每条 `(频带, 时间带)` 条带乘 `1 + g`（`g` 零初始化）；旁路 `conv1→GELU→conv2`
  的残差分支，`conv2` 权重与偏置**零初始化** → 第 0 步输出与输入**逐位相同**。
- **保留原始响度**：只做乘性频带增益与加性残差，不做 RMS 归一化、不改整体电量。

### 4.2 Module B — `AcousticStateSparseExpertAdapter`

- 声学状态：从同一个 Log-Mel 计算 `(B, 17)`（8 频带 log 能量均值/标准差 + 高低频比），
  **仅音频统计**，detach（路由器可训练、前端不经其求导）。
- 路由器：`Linear(17→64)→GELU→Linear(64→4)`，Top-2（V5 为 dense）+ 重归一化门控。
- 专家：在冻结基座的每个注意力 `q_proj`/`v_proj`（encoder+decoder+encoder_attn）挂
  `SparseExpertLoRALinear`（4 个 LoRA 专家，`r=8, α=16`，`B` 零初始化）。
- 负载均衡辅助 Loss：Switch 式 `E · Σ_e f_e · P_e`（均衡 ≈ 1，塌缩 ≈ E）。
- **推理绝不使用严重程度标签**：路由器输入只有声学状态。

### 4.3 硬约束（单测断言）

| 约束 | 目标 |
|---|---|
| 可训练参数（V4） | ≤ **4.87M**，且 ≤ 2.0% 基座参数 |
| 第 0 步与基座/B2 等价 | `max|Δlogit| == 0.0`（V0/V2/V3/V4/V5） |
| 路由器梯度与负载均衡 | 路由器参数可获梯度；均衡 Loss 对塌缩路由升高 |
| 数值稳定 | fp32 与 bf16 autocast 前向 Loss 有限、非空 |
| 推理接口 | 模块 `forward` 不接受任何标签参数 |

## 5. 开发期诊断（已生成）

`dev_acoustic_profile.json`（`src/audits/exp003_acoustic_profile.py`）：`fold_00` 的
**train** 说话人，按严重程度分桶（control / mild / moderate / severe / profound），每组
给出 `n_speakers`、`n_utterances` 与四个描述统计（时长、高低频 mel 能比、谱倾斜、
静音占比），**无逐人明细、无 test 说话人**。该文件是描述性证据，不构成噪声抑制结论。

## 6. 本轮范围与边界

- **本轮只做**：规格与配置冻结、模块实现、CPU 单测、train-only 声学画像。
- **本轮不做**：任何 GPU 训练、任何外层测试评估、Block-2 数据访问、Phase 2。
- 后续若获批训练，沿用 EXP001 的统计规程（配对 Bootstrap + 精确置换 + Holm），
  15 折外层结果在 `gate_c_phase1` 式回执中报告。
