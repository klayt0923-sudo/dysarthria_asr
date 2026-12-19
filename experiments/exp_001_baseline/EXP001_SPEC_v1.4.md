# EXP001_SPEC v1.4 — Gate C 工程修复与探索性归档（冻结）

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP001` |
| 版本 | **v1.4（取代 v1.3）** — 工程修复版 |
| 状态 | Phase 1 = `EXECUTION COMPLETE — SCIENTIFIC ACCEPTANCE HOLD (EXPLORATORY)` |
| 前序 | `EXP001_SPEC_v1.3.md`（Phase 1 运行时的冻结规格） |
| 本轮性质 | **纯 CPU 工程修复**（`CUDA_VISIBLE_DEVICES=""`）；**未启动 Phase 2、未占用 GPU** |

> v1.0–v1.3 均已作废。**v1.4 是当前唯一有效的 EXP001 规格。**
> 本版不改变已完成的 Phase 1 数据；`gate_c_phase1/` 的历史交付物保持原样，仅按授权方
> 要求在报告/回执头部标注探索性归档、在 `resource_summary.json` 中修正两处 GPU·h。

---

## 1. 本版变更（全部为工程修复，不改假设、不改统计规程）

| # | 修复 | 落点 |
|---|---|---|
| E1 | **强制恢复 `best.pt`**：`Engine.run()` 结束时显式加载 `best.pt` 并断言 `loaded_best_step == best_step`；`train_and_evaluate()` 推理前使用恢复后的权重；记录 `best_step / final_step / loaded_best_step / ckpt_sha256 / best_sha256`；缺失或失配硬报错；`best.pt` 只在**新最优**时写入（此前的实现每次保存都覆盖 `best.pt`，会用末步权重污染最优快照）；`prune_ckpt_dir()` 仅在测试推理完成后执行 | `src/train/engine.py`、`src/train/run_loso_exp001.py` |
| E2 | **锁定 `max_new_tokens=64`**：`EXP001_SPEC_v1.4.md`、`gate_c/config_phase1.json`、`gate_c/gate_c_config.yaml` 三处统一为 64；训练入口强制校验**唯一配置源与 sha256**（`PINNED_CONFIG_PATH` / `PINNED_CONFIG_SHA256`），拒绝其它路径、拒绝哈希漂移、拒绝 seed 覆盖 | `src/train/run_loso_exp001.py`、`gate_c/config_phase1.json` |
| E3 | **梯度累积边界**：删除 `train_step()` 的 `sub = batch[g::accum] or batch`；仅对非空 micro-batch 反向、按实际非空数缩放 Loss；`accum_micro_batches()` 单测覆盖剩余样本 `{1,2,3,4,5,15,16}` 无重复样本 | `src/train/run_loso_exp001.py` |
| E4 | **音频覆盖审计**（fail-closed）：逐折核对 train/val/test 预期 vs 实际 M5 = 21,381 条；零静默跳过；同键 SHA256 冲突报错；验证 `B2 == B3` 逐条一致且 `B1` 仅 Control | `src/audits/audio_coverage.py` → `gate_c_phase1/train_val_audio_coverage_audit.json` |
| E5 | **加固 `recompute_full_loso.py`**：接入真实 `jsonschema`（`predictions_schema.json`，Draft 2020-12）校验；强制 `protocol_id == "loso_15fold_v1_1"`；无条件校验全部 15 折（不再依赖 `--expect-total`）；补齐缺折 / 错协议 / 非法字段 / 重复 / 错词表的负向单测 | `src/eval/recompute_full_loso.py`、`tests/test_exp001_v14_cpu.py` |
| E6 | **修正历史 GPU·h**：从前后两段会话日志重算 `fold_01/B1`、`fold_08/B1` 真实累计耗时并更新 `resource_summary.json`；在 `gate_c_phase1/receipt.md` 与 `GATE_C_PHASE1_REPORT.md` 标注 `EXECUTION COMPLETE — SCIENTIFIC ACCEPTANCE HOLD (EXPLORATORY)` | `gate_c_phase1/` |

---

## 2. 冻结参数（与 v1.3 相同，唯 E2 修正解码预算）

- 协议 `loso_15fold_v1_1`；seed 42；系统 `B0`–`B3`；M5 单通道；无 RMS 归一化、无增强。
- AdamW（`wd=0.01`, `betas=(0.9, 0.999)`）；`lr=1e-4`（B1/B2）、`1e-5`（B3）；
  LoRA `r=16, alpha=32, dropout=0.05, targets=[q_proj, v_proj]`；有效 batch 16（4×4）；
  bf16 训练；Cosine + 10% warmup；`max_grad_norm=1.0`；`max_epochs=10`；
  每 0.5 epoch 验证；early stopping patience 4 次评估。
- **解码**：greedy，**`max_new_tokens=64`**（v1.3 的 `config_phase1.json` 与规格表写 16，
  与 `gate_c_config.yaml` 的 64 冲突；v1.4 统一为 64 并锁定哈希）；不传 `language`/`task`。
- **选点**：`B1` 仅 2 位对照（1,530 句）；`B2/B3` 混合（3,060 句）。
- 统计：配对 speaker bootstrap（B=10,000，seed=2000）；精确符号翻转置换（2¹⁵=32,768）；
  Holm-Bonferroni（m=3，α=0.05）。假设编号统一为 `H1: B2−B1`、`H2: B3−B2`、`H3: B2−B0`。

---

## 3. Phase 1 归档状态：探索性

- **EXECUTION COMPLETE**：60/60 单元完成（2026-12-19 10:42:27），独立复算 PASS。
- **SCIENTIFIC ACCEPTANCE HOLD (EXPLORATORY)**：Phase 1 结果已作为**探索性证据**用于
  EXP003 的假设形成（见 `experiments/exp_003_innovation/EXP003_SPEC_v0.1.md`），但
  在以下修复落地前不作为 Gate C 科学回执接受：
  - E1（`best.pt` 恢复）：Phase 1 的测试推理使用**末步**权重，而非记录的最优步权重；
  - E2（`max_new_tokens`）：Phase 1 实际用 16（`config_phase1.json`），与规格表 16 一致，
    但与 YAML 的 64 冲突，现已统一锁定 64，后续运行将不同；
  - E6（GPU·h）：两处跨会话续跑的真实耗时此前只记录了最后一段。
- **Phase 2 暂缓**（seed 43/44 不启动），待上述修复经授权方评审后再议。

## 4. 真实的 Phase 1 GPU·h 修正（E6）

由每段会话日志的 `started` 时间 + 日志文件 mtime 的会话边界，减去同会话其它已完成单元
的账本 `elapsed_s`，得到被中断单元的第一段耗时：

| 单元 | 账本（续跑段） | 前段（日志重建） | 真实累计 |
|---|---|---|---|
| `fold_01/B1` | 3,087.5 s | 3,341.6 s | **6,429.1 s（1.79 h）** |
| `fold_08/B1` | 649.8 s | 9,055.3 s | **9,705.1 s（2.70 h）** |

合计 **106.9 → 110.4 GPU·h**（B1 28.2 → 31.6 h）。其余 58 个单元单段完成，账本值即真实值。

---

## 5. 与 v1.3 的其它关系

- 假设、终点、流程、统计方法、数据切分、词表均未改动；v1.3 的 §2/§4/§5 继续有效。
- 新增单测：`tests/test_exp001_v14_cpu.py`（纯 CPU，无音频、无权重）。
- 未启动任何训练；本轮全部为 CPU 代码修复与文档。
