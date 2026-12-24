# EXP003_SPEC v2.0 — 修订架构（冻结基座 LoRA + 深层专家/路由/门控/动态偏置 + 三个 P0 工程修复）

| 字段 | 值 |
|---|---|
| 实验 | `EXP003` |
| 版本 | **v2.0（修订设计；v0.1–v0.3.2 文件全部保留，不覆盖）** |
| 授权编号 | `DSR-EXP003-V2-IMPLEMENTATION-CPU-T4-S0-REV1` |
| 基线 commit | `3f6b764`（新代码均在独立新文件，旧 `exp003_adapters.py` / `engine.py` / 旧测试 0 diff） |
| 冻结配置 | `experiments/exp_003_innovation/exp003_v2_config.yaml`，SHA256 **`8f5256a23134eba57c8dcce2a2bf47013525a24afc8e73388620ed7d155c5f28`** |
| 入口 | `src/train/run_exp003_v2.py`、`src/models/exp003_v2_adapters.py`、`src/train/engine_v2.py`、`scripts/package_dataset_v2.py`、`scripts/exp003_v2_smoke.py`、`scripts/exp003_v2_offline_eval.py`、`tests/test_exp003_v2_cpu.py` |

## 1. 归档状态

旧版 v0.3.2 结果登记为：**`EARLY_STOPPED / INCOMPLETE 12 OF 14 / EXPLORATORY`**（详见 `EXP003_v0_STATUS.md`）。v0.x 的 12/14 探索性结果、规格、代码、测试**原样保留**，不得替代正式检验。

## 2. 修订架构（M1–M4，V1 为对照参考）

- 基座 `openai/whisper-small.en` **冻结**（241,734,144 参数；`model.safetensors` SHA256 `6014ac49…`）；**彻底移除旧 Module A**；全部 LoRA `alpha/r = 2`、`dropout = 0`、B 零初始化。
- `Enc+Dec` 全部注意力（encoder self、decoder self、decoder cross）`q/k/v/o`：`r=8`；
- `Dec` 全部 FFN `fc1/fc2`：`r=8`；
- `Enc` L0–7 FFN `fc1/fc2`：`r=8`；
- `Enc` L8–11 `fc1`：Shared `r=4`；
- `Enc` L8–11 `fc2`：Shared `r=4` + 并联 `K=4` 专家（每专家 `r=2`，向量化 `einsum` 实现）；
- 仅 `Enc` L8–11 挂每层独立 Router `Linear(768, 4, bias=True)`（M1–M4）；仅 M3/M4 挂每层独立 Gate `Linear(768, 1, bias=True)`（零初始化 → 初始 `g=0.5`）；
- 变体语义：`V1` = 全 LoRA 共享参数（含专家参数但前向不使用；无 router/gate）；`M1` = V1+Router（Top-2，动态偏置恒 0，`g≡0.5`）；`M2` = M1 + 动态偏置更新（无辅助 Loss）；`M3` = M2 + 学习 Gate；`M4` = M3 改为 4 专家 Dense（`p=softmax(logits)`，每句 `g` 由 Gate 学得，偏置不更新）。

### 前向与路由数学（严格对齐）

- `h = LN_ffn(x).detach()`；Router/Gate 计算、Top-2、softmax、sigmoid、动态偏置与统计**强制 FP32**。
- `logits = W_router(h) + c_router`；`M1/M2/M3`: `S = Top2(logits + dynamic_bias)`，`p = softmax(logits[S])`（**混合权重不含 dynamic_bias**）；`M4`: `p = softmax(logits)`（全部 4 专家）。
- `g`: `M1/M2` 固定 `0.5`；`M3/M4` = `0.05 + 0.90 * sigmoid(W_gate(h) + c_gate)`（逐帧）。
- `z` = `fc1(x) + SharedLoRA_fc1(x)` 经原激活（GELU）后的 3072 维特征；
  `FFN_out = fc2(z) + SharedLoRA_fc2(z) + valid_mask * g * Σ_k p_k ExpertLoRA_k(z)`。
- P0-1 `valid_mask`：`mel = ceil(samples/160)`；`enc_valid = ceil(mel/2)`（Whisper Conv1 stride1 + Conv2 stride2 对齐 1500 帧）。尾部 zero-padding 的 `valid_mask=0`，**句内真实静音段仍为 1**；padding 不参与专家残差、路由统计、动态偏置与机理分析。

### 精确可训练参数硬断言（偏差 1 个参数即报错）

| 变体 | 可训练参数 | 组成差异 |
|---|---|---|
| `V1` | **3,244,032** | 全部 LoRA（含专家参数，前向不用） |
| `M1` | **3,256,336** | V1 + 4×Router（+12,304） |
| `M2` | **3,256,336** | 同 M1（dynamic_bias 为 buffer） |
| `M3` | **3,259,412** | M1 + 4×Gate（+3,076） |
| `M4` | **3,259,412** | 同 M3 |

### 初始化硬规范

所有 LoRA-B 零初始化；LoRA-A `U(-1/√fan_in, 1/√fan_in)`，4 专家 LoRA-A 独立随机初始化；Gate 权重/偏置零初始化（初始 `g=0.5`）；Router 权重 `N(0, 0.01)`、偏置零；**同折同 seed 下 M1–M4 共享部分初始化逐位一致**；Step-0 与冻结基座 `max|Δlogit| == 0.0`。

### 动态偏置均衡（仅 M2/M3，FP32 persistent buffer，无辅助 Loss）

- `gamma = 1e-3`；跨 `grad_accum` 全部非空 micro-batch 累加有效帧 `N` 与专家入选次数 `C_k`（断言 `Σ C_k == 2N`，逐层）；
- 每次**真实成功的 optimizer step** 更新一次：`q_k = C_k / (2N)`，`d_k = sign(0.25 - q_k)`，`b_k += 0.001 * (d_k - mean(d))`；
- eval/generate 保留偏置但严禁更新；`best.pt` 与 `ckpt.pt` 均保存并恢复 `dynamic_bias`。

## 3. 三个 P0 工程项

- **P0-1 Padding Mask**（见上 §2；实现 `valid_frame_mask_from_samples`；padding 不参与残差/统计/偏置/机理分析）。
- **P0-2 FP16 GradScaler 跳步修复**（`engine_v2.py`，独立于旧 `engine.py`）：
  - 记录并持久化 `attempted_steps / successful_steps / overflow_skips / scaler_scale`；
  - **仅当 optimizer 真实执行参数更新时**才推进 scheduler、`successful_steps`、验证时钟与 `dynamic_bias`；
  - 可恢复 overflow：`scaler.scale(loss).backward() → unscale_ → clip(1.0) → 检测非有限梯度 → 清空梯度与路由计数 → scaler.update() → 重试同一有效 batch`（墙上耗时累加）；**连续 3 次溢出 → `ScalerOverflowAbort` 硬中止**；
  - 严格顺序：`scaler.scale(loss).backward()` → `scaler.unscale_(opt)` → `clip_grad_norm_(1.0)` → `scaler.step` → `scaler.update`。
- **P0-3 逐折白名单打包器**（`scripts/package_dataset_v2.py`，纯 CPU 校验，不上传真实音频）：
  - 每折独立白名单包：`fold_05`、`fold_08` 严格 **11,695 train / 2,040 val**；硬断言 **0 test、0 Block-2、0 匿名盐、0 原始身份映射、0 完整 manifest**；
  - 仅字段 `[utt_id, spk_anon, block, prompt_id, role, severity_band, cohort]`；固定 schema `exp003_v2_whitelist_bundle_v1`。

## 4. 报告字段（`d1_report.json` v2 扩展）与零重训门控干预

报告严格覆盖：逐匿名说话人 WER、逐严重度 WER（`mild/moderate/severe/profound/control`）、编辑数与参考词数、各层有效帧数、Top-2 入选率与槽位占比、6 种专家组合分布、动态偏置轨迹、门控均值/标准差/分位数、专家残差范数、专家输出两两余弦相似度；以及 `best/final/loaded_best_step`、`ckpt_sha256/best_sha256`、`precision`、`max_new_tokens=64`、`nonfinite_count`、`attempted/successful/overflow_skips/scaler_scale`、峰值 VRAM、耗时。

**M3 best.pt 内部验证 4 项零重训门控干预**：
- `(A)` 原始动态门控；
- `(B)` 强制 `g = 0.5`；
- `(C)` 强制专家残差为 0；
- `(D)` 每句有效帧内将门控序列循环平移半长（`roll(g[1..L], L//2)`；padding 门值仍为 0；每句有效帧门值边际分布不变）。

**独立只读脚本** `scripts/exp003_v2_offline_eval.py`：后续对历史 `V0/V1 best.pt` 做纯内部验证推理（权重摘要、切片、解码配置、历史 FP16 跳步核查逻辑）；本轮仅 CPU 单测。

## 5. 冻结科学放行线 D2-1 – D2-9

- **D2-1** 架构与精确参数：冻结基座、移除 Module A；V1=3,244,032，M1/M2=3,256,336，M3/M4=3,259,412（差 1 参数即报错）。
- **D2-2** Step-0 等价：`max|Δlogit| == 0.0`；同 fold/seed 下 M1–M4 共享初始化逐位一致。
- **D2-3** 路由语义：`h` detached；路由/门控/Top-2/softmax/sigmoid/偏置/统计 FP32；动态偏置仅 M2/M3、无辅助 Loss、`Σ C_k == 2N`、混合权重不含 dynamic_bias；`best.pt` 与 `ckpt.pt` 存取 `dynamic_bias`。
- **D2-4** P0-1/2/3 工程门：P0-1 mask 正负测试；P0-2 overflow 不推进成功步/调度/偏置、3 连溢出中止；P0-3 白名单隔离负测试 + 精确计数 11,695/2,040。
- **D2-5** 有条件单 T4 工程 Smoke：M1–M4 各 4 个真实成功步、Step 2/4 eval、M3 Step 2 真子进程退出后从 `ckpt.pt` 恢复、`best.pt` 恢复 + 真实 generate(64)、M3 A/B/C/D、完整报告字段、0 NaN/Inf、`best==loaded`、≤3,600 GPU·s。
- **D2-6** D1-v2 主终点（需新授权后才跑 8 单元 = 2 折 × M1–M4）：患者 Macro WER 与逐严重度拆解；**原先“Null 率随严重度严格单调”取消，降级为探索性报告项**。
- **D2-7** 门控干预特异性（M3 best.pt）：报告 A/B/C/D 四组指标；C 在残差活跃时须与 A 有差异；D 保持每句有效帧门值边际分布不变、padding 门值为 0。
- **D2-8** 数据卫生：D1-v2 仅用逐折白名单的 train/val；0 test、0 Block-2；包/报告无盐、无原始身份、无患者原始文本。
- **D2-9** 合规与放行：无新授权不启动 D1-v2/L40S 15 折/外层 test/Block-2/Phase 2；冻结 config sha 锁定；commit 锁定；遵守 UASpeech LICENSE（禁止再分发音频，仅私有白名单包）。

## 6. 三处 v0.3.2 科学勘误

1. **同意删除 Module A，但不得定性为“纯负资产”**：V4 相对 V3 在 fold_05、fold_08 分别改善 **8.43 pp、9.01 pp**，存在架构搭配效应；删除的依据是收益不稳定及系统复杂度，而不是“纯负资产”。
2. **V1 相对 V0 的收益归因不充分**：V1 相对 V0 同时改变了 Attention 投影范围、LoRA Rank、Dropout 与 FFN 覆盖，暂不能将收益完全归因于 FFN；V1 对照 WER 同样优于 V0，不足以证明其伤害正常语音。
3. **`max_expert_load = 1.0` 的含义**：Top-2 下 `max_expert_load=1.0` 表示同一专家被所有样本选中，不等价于独占全部路由权重（V3/V4 定性为**路由集中与专家分化不足风险**，V5 保留硬塌缩记录）。

## 7. 数据许可核查摘要（本地 UASpeech `LICENSE.txt`）

- 路径：数据根目录（lab-3090 与 r10 仓库外 UASpeech 数据集的 LICENSE.txt，同源），SHA256 2da6244db05e1ec2d6161266a2fbf68054128e16c0be70981c24ed8d8e1bbec1（2,195 B）；readme_UASpeech.txt SHA256 9d2d12f9265ab3590c8704dbc6fad00c765dab8e7b9f9721db2316889fbe3b77。
- 条款要点：**明确禁止再分发音频/视频**（仅限本机构内使用）；学术/政府实验室可用于科研并训练模型、可再分发“训练所得模型”（前提：无法从模型重建原始波形/视频）；引用需给出 Kim et al., Interspeech 2008 文献；不得用 University of Illinois 名义背书。
- 对 v2.0 工作约束：**不得公开上传真实音频或完整 manifest**；白名单包仅私有、仅匿名 `SPK_xxx`、不含盐/身份映射；Kaggle Smoke 只使用合成数据。

## 8. 版本保留与预算

- 旧版规格 `EXP003_SPEC_v0.1–v0.3.2.md`、旧代码、旧测试（`tests/test_exp001_v14_cpu.py`、`tests/test_exp003_cpu.py`、`tests/test_exp003_d1_cpu.py`）、旧 12/14 结果**全部保留原样**；本轮 **0 diff**。
- **正式运行环境（核正）**：因 UASpeech `LICENSE.txt` 明确禁止向机构外再分发音频，正式 D1-v2 **改为在机构内网 r10 L40S（`--precision bf16`）上承接 EXP001 完工后的空闲窗口运行**（不再走 Kaggle 平台）；依据 EXP001 战线 A 实测（L40S bf16，micro_batch 4 × grad_accum 4 = 16 utt/step）步时约 **0.52–0.59 s/step**（含 eval 摊销），估算 **8 单元 M1–M4 约 12–18 GPU·h、12 单元 V0/V1/M1–M4 约 18–27 GPU·h**（含 2,040-utt 全量 eval；若训练期 eval 仅 CE 取下限）。
- **精度与基线入口核查**：`run_exp003_v2.py` / `exp003_v2_smoke.py` 的 `--precision` 支持 `fp16 | bf16 | fp32`；`bf16` 走 CUDA autocast 且不启用 GradScaler，Router/Gate/动态偏置/统计仍强制 FP32。V1 已由 `exp003_v2_adapters.inject_v2` 支持（3,244,032 参数）；V0 未在 v2 新文件中定义（需另接 v0.x 适配器），V1 尚未加入 smoke CLI/driver 的 variant 列表（仅缺极小编排扩展）。
- Smoke 硬上限 **3,600 GPU·s**；D1-v2 八单元正式预算在 T4 Smoke 实测吞吐后填写（`budget.d1_v2_budget_gpu_hours: null`，见回传第 10 项）。
