# EXP003_SPEC v0.3 — D1 入口加固（G1–G6；仅入口，不改模型架构）

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP003` |
| 版本 | **v0.3（取代 v0.2；v0.1 / v0.2 文件保留不覆盖）** |
| 状态 | **已批准 CPU 设计 / 入口加固；无任何 GPU 训练**（`CUDA_VISIBLE_DEVICES=""`） |
| 基座 | `openai/whisper-small.en`，**冻结**（实例化 241,734,144 参数） |
| 冻结配置 | `exp003_config.yaml`（v0.3；唯一配置源，入口校验 SHA256） |
| 入口 | `src/train/run_exp003_d1.py`（v0.3） |
| 改动边界 | **只改入口**；`src/models/exp003_adapters.py` 架构与参数完全未动 |

---

## 1. v0.3 变更（GPT 复审 G1–G6）

| # | 修复 | 落点 |
|---|---|---|
| G1 | **累计预算跨会话持久化**：默认总预算硬锁 **45 GPU·h = 162,000 s**；`BudgetLedger` 把 `used_seconds` 原子写入 `d1_budget.json`（tmp + `os.replace`）；**失败/中断尝试耗时也计入**（每次尝试 `try/finally` 计时后 `charge`）；剩余 ≤ 0 时入口硬拦截（退出码 3） | `run_exp003_d1.py` |
| G2 | **路由塌缩与全验证统计**：Sparse（V3/V4）判据 = 全验证集 `max_expert_load ≥ 0.85` **且** `max_mean_prob ≥ 0.85`（仅 load 会在随机初始化下因 top-2 平局顺序误报；均匀概率路由不判塌缩）；Dense（V5）判据 = 全验证集 `max_mean_prob ≥ 0.85`（dense 的 expert load 恒为 1.0，**不得**用于 V5，否则误报）；完整验证集路由统计（逐专家均值概率、逐专家 load、熵、归一化熵） | §3、`run_exp003_d1.py` |
| G3 | **设备统一与真实推理**：训练/验证/推理的 input 与 labels 均显式统一到同一 `device`；新增 `generate_hypotheses()`（真 `model.generate(max_new_tokens=64, greedy)`）并在 **`best.pt` 恢复后的模型**上执行；单测覆盖真实 `generate` | §4、单测 |
| G4 | **幂等与指纹锁定**：固定随机种子（torch/random/numpy）；基座模型目录 SHA256（`model_fingerprint`）；参数量校验（基座 = 241,734,144）；单元身份 `unit_identity = sha256(fold|variant|cfg_sha|model_sha|seed)`；断点目录写 `identity.json`（不匹配即 `IdentityMismatch`）；完成单元记入 `d1_done.json`，重启后 **幂等跳过、不重复训练** | §5、`run_exp003_d1.py` |
| G5 | **Block-2 硬隔离与披露**：Block-2 保留录音（`block2_split.csv` 中 28 个说话人的 B2 = 28 个 `(spk,B2)` 对，`block2_ctest_pbdsr2024.csv` 的 15 个测试 (spk,B2) 为其子集）纳入硬隔离名单：D1 的 train/val 构造时**排除**这些录音，`assert_no_block2_leak()` 一旦发现进入 train/val **立即抛 `TestAccessError`**；跨折患者重叠与历史 Phase 1 暴露见 §6 | §6、`run_exp003_d1.py` |
| G6 | **异常与遥测**：异常返回**非零退出码**（2 通用 / 3 预算 / 4 test&Block-2&协议&身份 / 5 NaN&Inf / 6 OOM / 7 路由塌缩）；入口内置 NaN/Inf/OOM 检测；异常时原子写出失败报告 `d1_failure.json`；记录 `peak_gpu_mem_mb`、`steps_per_s`、`utts_per_s`、`steps_this_run` | §7、`run_exp003_d1.py` |

## 2. 两处文档勘误（本轮）

- 覆盖 4 个严重等级的 **(折对) 候选组合数 = 26**（此前口述的 25 有误；`loso_15fold.csv` 的 15 折两两配对中恰有 26 组使 4 位 val 患者覆盖 mild/moderate/severe/profound 全部 4 级；seed=42 破平选 `fold_05`+`fold_08`）。
- `V6` 参数占比 = **1,795,224 / 241,734,144 = 0.743%**（v0.2 文档中的 0.742% 已同步更正）。

## 3. Router 指标（全验证集，G2）

`router_stats` 字段（V3/V4/V5 有；其余为 `null`）：

- `n_examples`、`n_experts=4`、`top_k=2`、`dense`（V5=true）
- `mean_prob_per_expert`（4 维）；`routing_load_per_expert`（4 维）
- `max_expert_load`（Sparse 用）；`max_mean_prob`（Dense 用）
- `router_entropy_mean`、`router_entropy_normalised`（÷ln 4）

判据：`router_collapsed = (V5 ? max_mean_prob : max_expert_load 且 max_mean_prob) ≥ 0.85`。正常 V5 的 load 为 1.0 但概率均匀（≈0.25），**不判塌缩**；V3/V4 均衡 ≈0.5（load）且概率 ≈0.25；均匀概率 + 固定 top-2 平局顺序不判概率塌缩；概率塌缩（one-hot）时 load 与 max_mean_prob 同时 ≥0.85 才判塌缩。

## 4. 设备与推理（G3）

- `train_step` / `evaluate_validation` / `_chunk_loss` / `full_val_router_stats` 中 input 与 labels 都 `.to(device)`（同一 device）。
- `generate_hypotheses(model, ids, feats_fn, tok, device, max_new_tokens=64, batch=8)`：`model.eval()`、`torch.no_grad()`、greedy、`max_new_tokens=64`，input 移到 `device`；训练结束后 `Engine.run()` 已强制恢复 `best.pt`，推理就在恢复后的模型上做，并断言 `loaded_best_step == best_step`。

## 5. 幂等与指纹（G4）

- `model_fingerprint(model_dir)`：按相对路径排序的 (path, size, sha256) 摘要。
- `params_digest(model)`：`name:numel` 摘要；基座参数量必须等于 config `base_params`（241,734,144），否则 `ProtocolViolation`。
- `unit_identity(fold, variant, cfg_sha, model_sha, seed)`；`ckpt/<fold>_<variant>/identity.json` 记录身份，重启 resume 时身份不符即 `IdentityMismatch`。
- `d1_done.json`：每完成一个 `(fold,variant)` 单元原子记录身份与本轮摘要；重启后 `d1` 入口先查完成表，**已完成单元跳过**（`skipped` 计数，不创建模型、不训练）。
- 种子固定：`torch/random/numpy` 在每次 `train_variant` 起始按 `seed=42` 重置。

## 6. G5 隔离与披露（必须随回执）

**Block-2 保留录音（硬隔离）**：`block2_split.csv`（`role=test`）与 `block2_ctest_pbdsr2024.csv`（`split=test`）中所有 `(spk_anon, block)` 对，共 **28 个 `(spk,B2)` 对**（每个说话人的 B2 块）。D1 的 train/val 构造时排除它们；任何进入 train/val 的保留录音都会立即触发 `TestAccessError`；`role='test'` 与 `block2_ctest_pbdsr2024` 协议同样被拒绝。

**跨折患者重叠**：15 折 LOSO 的相邻折训练集共享 22/23 位说话人；D1 的 4 位 val 患者（`fold_05` 的 2 位 + `fold_08` 的 2 位）来自同一个 28 位说话人池，一位患者在某一折位于 val，在另一折位于 train。**D1 不是独立重复**；任何基于 D1 的结论只作为内部开发筛选信号，不做显著性推断。

**历史 Phase 1 暴露（如实披露）**：EXP001 Phase 1（15 折、seed 42）的探索性结果已用于 EXP003 的假设形成（已完成并公开）；D1 不使用也未查看任何外层 test 数据（`test` 角色被硬拒绝），Block-2 数据从未进入 D1。

## 7. 入口与退出码（G6）

- 命令：`python -m src.train.run_exp003_d1 --out <report.json> --out-dir <dir> --model-dir ... --audio-root ...`（生产路径需 CUDA + 音频；本仓库本轮未执行）。
- 退出码：`0` 全部成功；`2` 通用异常；`3` 预算耗尽/超限；`4` test/Block-2/协议/身份违规；`5` NaN/Inf；`6` OOM；`7` 路由塌缩。
- 任何异常都会把 `{status, error_type, error, unit, config_sha256, timestamp}` 原子写入 `out_dir/d1_failure.json`；报告 JSON 与预算账本同样原子写出。

## 8. 本轮范围

- 仅 `run_exp003_d1.py` + 配置 v0.3 + v0.3 规格 + 单测 + 文档勘误。
- **未改动** `src/models/exp003_adapters.py`（Module A/B 架构与参数）；**未开 GPU**；Phase 2 仍未启动。
