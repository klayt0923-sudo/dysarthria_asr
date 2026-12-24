# EXP003_SPEC v2.0.1 — R1–R6 整改 + 方案 A（12 单元，r10 L40S bf16，30 GPU·h）

| 字段 | 值 |
|---|---|
| 实验 | `EXP003` |
| 版本 | **v2.0.1**（旧 `EXP003_SPEC_v2.0.md` 与 `exp003_v2_config.yaml` 逐字节保留，零 diff） |
| 授权编号 | `DSR-EXP003-V201-CPU-FIX-L40S-S0-R10-REV2` |
| 基线 commit | `18f3777` |
| 冻结配置 | `experiments/exp_003_innovation/exp003_v201_config.yaml`，SHA256 **`1a09b5e4121cdb1813845a1c75d0f103080b3aea52b7c1afc4011cc432edb411`** |
| 正式入口 | `src/train/run_exp003_v2_d1.py`（`--mode d1` / `--mode smoke` 严格隔离） |

## 1. 方案 A 运行配置（冻结，R5）

`device=r10_L40S`、`precision=bf16`、`master_weights=fp32`、`validation_precision=fp32`、
`seed=42`、`micro_batch=4`、`grad_accum=4`、`effective_batch=16`、`learning_rate=0.0001`、
`weight_decay=0.01`、`max_epochs=10`、`warmup_fraction=0.10`、`early_stopping_patience=4`、
`eval_every_epochs=0.5`、`max_new_tokens=64`、`selection_metric=val_ce_loss`、
`keep_best_checkpoint=true`、`d1_v2_units=12`、`d1_v2_budget_gpu_hours=30`、
`budget_seconds=108000`。单元 = 2 折（fold_05/fold_08）× 6 变体（V0/V1/M1–M4）= 12。

## 2. R1 — V0/V1 公平基线（统一分发，零无效专家参数）

- `exp003_v2_adapters.inject_v2` 对 `V0`/`V1` **直接调用历史冻结** `exp003_adapters.inject_variant(model, "V0"/"V1")`，不走 `ExpertFC2`；v2 中 V1 占位分支已移除。
- 精确可训练参数：**V0 = 1,769,472**（Q/V r=16 α=32 dropout=0.05，无 FFN）；
  **V1 = 3,244,032**（Q/K/V/O + Enc/Dec 全部 FFN r=8 α=16 dropout=0）；M1/M2 = 3,256,336；M3/M4 = 3,259,412（冻结不变）。
- 硬断言/单测：V0/V1 无任何 `expert_A/expert_B/router/gate` 参数；V1 全部 Enc/Dec FFN 为 r=8；
  首次正常反向后所有预期 LoRA 参数 `grad is not None`；与历史适配器的目标模块集合、Rank、Alpha、Dropout 逐项等价。

## 3. R2 — 正式 D1-v2 生产入口

`src/train/run_exp003_v2_d1.py`：
- `--mode d1` 与 `--mode smoke` 严格分离；smoke 分支运行后立即 `return`，绝不自动进入正式训练。
- 真实 UASpeech M5 音频读取与特征提取；**打开音频前**白名单逐条核验（`AuditedAudioView` / `precheck_utterance`），
  并先核验白名单文件 SHA256；固定 fold_05/fold_08、6 变体、seed=42（Python/NumPy/Torch/CUDA 随机态完整初始化）。
- L40S `bf16` autocast + FP32 主权重；FP32 验证 + `generate(max_new_tokens=64)`；0.5 epoch 验证；
  原子断点；`patience=4` 纯验证 CE 选点；`best.pt` 严格恢复 + 全量验证推理（M3 含 A/B/C/D 零重训干预）。
- 账本：`completion_ledger.jsonl`、`failure_ledger.jsonl`、`budget_ledger.json`；
  硬上限 **108,000 s = 30 GPU·h**（失败/重启/验证/干预全计费）；已完成单元幂等跳过；
  固定代码/配置/基座/数据切片 SHA256 摘要写入报告与完成台账。
- **model.train() 修复**：每个训练步显式 `model.train()`；`evaluate_v2()` 在 `finally` 中恢复原模式，引擎在每次 eval 后断言训练模式已恢复（保护 V0 dropout=0.05）。
- **逐微批反传修复**：`make_train_loss_fn()` 对每个非空 micro-batch 缩放 Loss 后立即 `.backward()`（不再累积 4 个计算图）；引擎识别 detached 标量走 external-backward 路径。

## 4. R3 — 白名单 4 项漏检堵死

- `load_fold_roles()` 拒绝重复 `(fold_id, spk_anon)`；
- `validate_bundle()` 强制 `utt_id` 唯一、`block ∈ {B1,B3}`、逐条与权威 fold-role 表及原始 manifest 交叉核验（spk/block/prompt/role/severity/cohort/M5）、`fold_05/fold_08` 严格 `11,695 train / 2,040 val`；
  `verify_bundle_file()` 在打开音频前复核文件 SHA256。
- 新增 4 项负向单测全部 REJECT：① 总数不变用重复行替换；② test 说话人伪标 train；③ 未知 block B9；④ 重复 fold-role 记录中 train 覆盖 test。

## 5. R4 — BF16 硬门禁 + 真实 autocast 单测 + 严格断点恢复

- **R4.1**：BF16/FP32（无 GradScaler）路径：非有限 Loss 在 `.backward()` 前立即中止（`NonFiniteLossError`）；非有限梯度/梯度范数在 `optimizer.step()` 前立即中止（`NonFiniteGradError`）；`scheduler`、`dynamic_bias`、`successful_steps` 均不推进；失败原因原子写入 `failure.json`。
  Router/Gate/动态偏置/统计在 `torch.autocast(..., dtype=torch.bfloat16)` 上下文内仍严格 FP32（`_fp32_eval` 对 CPU/CUDA 均禁用 autocast 后以 FP32 计算；单测使用真实 CPU bf16 autocast 校验输出与 FP32 基准逐位一致）。
- **R4.2**：`v2_load_state_dict` 严格校验：预期适配器键集合完全相等（0 missing / 0 unexpected）、全部可训练参数与 `dynamic_bias` 存在、shape/dtype/有限性一致、元数据（variant/fold/seed/precision/config_sha256/base_sha256）完全一致；`EngineV2.load` / `load_best` 均强制。3 项负向单测：删除 dynamic_bias / 删除 LoRA 参数 / M4 ckpt 载入 M3，全部硬失败。

## 6. R5 — 恢复原始科学放行线 D2-1 – D2-9

以同环境 r10 重训的 V0/V1 为准、未舍入值比较：

- **D2-1**：M3 两折患者 Macro WER ≤ 0.5950；
- **D2-2**：M3 相对同环境 V1 绝对改善 ≥ 1.00 pp；
- **D2-3**：任一单折相对 V1 恶化 ≤ 0.50 pp；
- **D2-4**：fold_05 相对同环境 V0 恶化 ≤ 0.50 pp；
- **D2-5**：M3 对照 Macro WER ≤ 同环境 V1；
- **D2-6**：M3 患者 Macro WER 严格低于 M2；
- **D2-7**：M3 相对 M4 绝对改善 ≥ 0.50 pp；
- **D2-8**：无持续专家塌缩、死专家及严重门控退化；
- **D2-9**：全部工程、数值、恢复、预算和隔离门禁通过。

原 v2.0 工程门禁统一改名 **E2-1 – E2-9**（见冻结配置 `e2_gates`），严禁覆盖 `D2-*`。

## 7. R6 — 路由四字段 + 报告脱敏 + 防静默截断

- `summarize_stats()` 显式输出：`expert_load`（C_k/N，目标 0.50）、`expert_slot_share`（C_k/(2N)，目标 0.25）、`mean_expert_weight`（目标 0.25）、`effective_expert_weight`（有效门控加权 C_k/N 加权 p_k，即 mean(g·p_k)）。
- **M4**：`top2_diagnostic_only=true`、`dense_activation_rate=1.0`、`collapse_metric_excluded_from_top2=true`；Top-2 仅作 logits 排名诊断，严禁据此误判塌缩；`detect_router_collapse` 对 M4 仅使用 dense `mean_expert_weight`/dead expert/activation rate。
- 正式报告**不写入任何原始预测文本（hypotheses）**；每人仅保留 `spk_anon/edits/ref_words/wer/utterance_count`（severity/cohort 另置 `speaker_meta`）；预测条数与输入 `utt_id` 集合严格一致校验（`assert_prediction_alignment`，绝不静默 zip 截断）；全量验证触发持续塌缩 → `CollapseAbort` 并落失败账本。

## 8. 归档与合规

- 旧 v0.3.2：`EARLY_STOPPED / INCOMPLETE 12 OF 14 / EXPLORATORY`；旧代码/旧测试/旧 v2.0 文件零 diff。
- 本轮**不启动 L40S Smoke**（须等 EXP001 60 单元全部完工 + 单独授权）；不启动正式 D1-v2、15 折 LOSO、外层 test、Block-2、Phase 2。
- Kaggle 历史含真实语料对象已按授权清理并落盘脱敏记录（见 `KAGGLE_CLEANUP_v201.md`）；机构内 UASpeech 原始副本核实完好，未触碰。
