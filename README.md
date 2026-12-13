# dysarthria_asr — 隐私安全的构音障碍语音识别研究仓库

构音障碍（Dysarthric Speech Recognition, DSR）研究的**纯文本事实源**。
原始音频、特征缓存与模型权重**永不入库**；仓库里只有可逐键复算的文本事实。

> 工作流：**Gemini（中控设计）+ GPT（独立审计）+ DSH（工程执行）+ GitHub（纯文本可复算事实源）**

---

## 1. 三条铁律

详见 [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md)。摘要：

1. **音频留本地，文本上仓库。** 任何第三方仅凭本仓库即可复算 CER/WER 与配对 Bootstrap 95% CI，
   无需音频与权重。
2. **严格防泄漏。** 以 `group_id = 说话人` 为不可分割切分单位；`session_id`（说话人×block）
   整批隔离；麦克风通道是重复测量而非独立样本；归一化统计量只能来自当前训练折。
3. **先审计、再 Smoke、最后开卡。** Gate A 纯 CPU 审计 → Gate B 1 轮 Smoke → Gate C 多种子嵌套实验，禁止跳级。

---

## 2. 目录结构

```
docs/                    研究规范与模板
  RESEARCH_PROTOCOL.md     核心铁律（本仓库宪法）
  SPEC_TEMPLATE.md         实验预登记规格书模板
  RECEIPT_TEMPLATE.md      实验回执模板
configs/                 数据切分协议与实验超参
  splits/                  纯文本 fold 定义（冻结）
  audit/                   Day-0 审计参数
scripts/                 门禁与通用工具
  guard_commit.py          commit 门禁（大小/后缀/脱敏/密钥）
  install_hooks.sh         安装 pre-commit 门禁
src/
  audits/                  Day-0 纯 CPU 审计代码
  data/ models/ eval/      预留：数据、模型、评测（EXP001 起填充）
experiments/
  exp_000_data_audit/      Day-0 数据侦察产物（已入库）
  exp_001_baseline/       EXP001 Gate A 规格书 + 切分 + 指标单测（已入库）
```

---

## 3. Day-0 数据审计结论（`exp_000_data_audit`）

完整报告见 [experiments/exp_000_data_audit/DATA_AUDIT_REPORT.md](experiments/exp_000_data_audit/DATA_AUDIT_REPORT.md)，
机器可读版本为 `dsr_data_audit.json`。

| 维度 | 结论 |
|---|---|
| 语料 | UASpeech（英文孤立词，脑瘫构音障碍 + 对照） |
| 规模 | **143,290** 个 wav / **21,382** 条话语 / **28** 位说话人（13 对照 + 15 患者） |
| 时长 | 去重后 **15.48 h**（含 7 路麦克风重复计数为 100.0 h） |
| 格式 | 16 kHz / 单声道 / PCM_16，无损坏、无 0 字节、无全静音 |
| 临床分层 | profound 4 / severe 3 / moderate 3 / mild 5 位患者（按清晰度 % 映射） |
| 文本 | 455 个提示词码 → **449** 个正交词形；**Prompt-Shared**（Jaccard 中位数 1.0） |
| 硬泄漏 | **0** 组跨说话人重复音频；**0** 条克隆通道 |
| 通道 | M2 仅覆盖 82.1% 话语；**M5/M6/M7 覆盖 100%** → 评测固定取 M5 |
| 电平 | 该发布版**已峰值归一化**（89.9% 文件峰值为 0 dBFS）→ 电平分析必须用 RMS |
| LOSO 可行性 | 零训练词为 **0** → 留一说话人在词覆盖层面完全可评估 |

### 已识别风险

- **长尾词结构上不存在**：受控词表使每位说话人都读完所有提示词，经典 Zipf 长尾不适用；
  分桶分析应按 `prompt_kind` + 词长，而非经验频次。
- **通道不全**：部分说话人平均可用通道数低至 3.67，做通道增广时必须按下标对齐，缺失通道不得补零冒充真实通道。
- **重度层样本少**（severe 仅 3 位说话人）→ 分层 CER 必须给配对 Bootstrap CI。
- **尾静音异常**：221 条话语 > 10 s（最长 56.9 s），训练前需裁尾或剔除。

---

## 4. 复现 Day-0 审计

```bash
# 纯 CPU，禁用 GPU
export CUDA_VISIBLE_DEVICES=""

python -m src.audits.scan_audio \
  --root <数据集根目录> \
  --out <WORK_DIR>/scan.jsonl --procs 24

python -m src.audits.run_all \
  --data-root <数据集根目录> \
  --scan <WORK_DIR>/scan.jsonl \
  --out-dir experiments/exp_000_data_audit
```

一体化脚本见 [experiments/exp_000_data_audit/run_audit.sh](experiments/exp_000_data_audit/run_audit.sh)。

---

## 5. 提交门禁

```bash
bash scripts/install_hooks.sh      # 安装 pre-commit 门禁（一次性）
python scripts/guard_commit.py     # 手动检查暂存区
python scripts/guard_commit.py --all
```

门禁会拦截：> 2 MB 的单文件、音频/张量/权重/归档后缀、`data/` 等禁止目录、凭证与私钥、
以及**任何文本文件中出现的真实说话人 ID**（必须使用 `SPK_xxx`）。

---

## 6. 隐私与数据可得性

- 原始语音属于敏感医疗/声纹数据，**不随仓库分发**，需向语料方申请授权后本地部署。
- 仓库内说话人一律使用**加盐哈希**匿名 ID（`SPK_001…`）；盐与映射表保存在仓库之外，永不入库。
- 本仓库不含任何音频、特征缓存、模型权重、日志或凭据。

---

## 7. 状态

| 阶段 | 状态 |
|---|---|
| Gate A — 纯 CPU 数据审计（`exp_000`，公开版已脱敏） | ✅ 完成 |
| Gate A v1.2 — 规格书 / 15 折 LOSO 切分 | ✅ 完成（`EXP001_SPEC_v1.2.md`，122/122 校验） |
| Gate A v1.2 — 严重程度分层验证集 | ✅ 完成（每折 1 mild/mod + 1 severe/prof + 2 control） |
| Gate A v1.2 — canonical 155 + 双 Block-2 协议 | ✅ 完成（协议 A 自定义 / 协议 B PB-DSR CTEST） |
| Gate A v1.2 — 归一化器 + `lexicon_id` 双词表 | ✅ 完成（`dsr-norm-v1.1`，0 空串 / 0 碰撞） |
| Gate A v1.2 — 指标 / Bootstrap / 精确置换单测 | ✅ 完成（59/59 + 27/27） |
| Gate A v1.2 — 权重离线验签 | ✅ 完成（9/9） |
| Gate A v1.2 — PEFT/LoRA 离线验签 | ✅ 完成（11/11，零初始化等价性 0.0） |
| Gate A v1.2 — commit 门禁（index blob + gzip fail-closed） | ✅ 完成（21/21） |
| Gate B — 单折 GPU Smoke（`fold_00`，GPU 1） | ✅ 跑通（23/23 断言，峰值 7.57 GB） |
| Gate B — 标准化 11 件套（`smoke_gate_b/`，授权 `DSR-EXP001-GATEB-B051109-GPU1`） | ✅ 交付 |
| Gate B — 端到端纯文本复算闭环 | ✅ 差值 0.000e+00 |
| Gate C — 重续训训练器（纯 CPU 预装配） | ✅ 完成（dry-run 46/46） |
| Gate C — 规格 v1.3 + 冻结超参 | ✅ 完成（`EXP001_SPEC_v1.3.md`） |
| Gate C — Phase 1 实跑 | ⏳ 待 GPT 签发授权 |

**下一步**：Gate C 训练器已装配并在纯 CPU 下验证（`gate_c/`）。**预算预警见 SPEC v1.3 §7：冻结超参预计需 56–138 GPU·h，而非 Smoke 外推的 12 h**，需授权方在开跑前裁决验证子集 / 频率 / 最大轮数。
按实测外推，15 折 × 4 系统约 **13 GPU·h/遍**，三种子合计约 **39 GPU·h**（不含数据加载与早停）。
