# exp_000_data_audit — Day-0 数据侦察

**门控级别**：Gate A（纯 CPU，全程 `CUDA_VISIBLE_DEVICES=""`，无训练、无开卡）
**日期**：Day-0
**性质**：只读侦察。不修改原始数据；对照组音频从只读归档中提取到**仓库外**的独立目录进行扫描。

---

## 产物

| 文件 | 内容 | 是否入库 |
|---|---|---|
| `DATA_AUDIT_REPORT.md` | 人读版审计报告（6 大项 + 风险 + 对 EXP001 的约束） | ✅ |
| `dsr_data_audit.json` | 机器可读审计（逐项对应任务书 6 问） | ✅ |
| `dsr_manifest.csv.gz` | **话语级**脱敏清单，21,382 行；复算 CER/WER 的唯一依据 | ✅ |
| `dsr_speaker_summary.csv` | 逐说话人汇总（匿名 ID + 临床分层） | ✅ |
| `dsr_vocab_freq.csv.gz` | 词 → token 频次、涉及说话人数、提示词类型 | ✅ |
| `run_audit.sh` | 一键复现脚本 | ✅ |
| `dsr_file_manifest.csv.gz` | **文件级**清单（143,290 行，含全量 SHA256） | ❌ 仅本地，见下 |

### 为什么文件级清单不入库

`dsr_file_manifest.csv.gz` 解压后约 25 MB，超过 2 MB 单文件红线；且逐文件绝对路径会暴露服务器目录结构。
它可由 `run_audit.sh` 在任何持有原始数据的环境中原样重算，因此**只保留在本地工作目录**，
其聚合结论（重复组数 = 0、克隆通道数 = 0）已写入 `dsr_data_audit.json`。

---

## 复现

```bash
DSR_DATA_ROOT=/path/to/UASpeech \
DSR_CTRL_ROOT=/path/to/control_audio \
bash experiments/exp_000_data_audit/run_audit.sh
```

单步：

```bash
export CUDA_VISIBLE_DEVICES=""
python -m src.audits.scan_audio --root <root> [--root <ctrl>] --out <WORK_DIR>/scan.jsonl --procs 24
python -m src.audits.run_all  --data-root <root> --scan <WORK_DIR>/scan.jsonl \
                              --out-dir experiments/exp_000_data_audit \
                              [--extra-root <ctrl>] \
                              --local-manifest <WORK_DIR>/dsr_file_manifest.csv.gz
```

**确定性**：审计输出的数字与机器无关；说话人匿名 ID 由盐决定，因此换机会得到不同的 `SPK_xxx` 排列
（盐保存在 `~/.dsr_private/anon_salt.txt`，仓库外）。同机同盐重跑结果逐位一致。

---

## 审计口径（关键定义）

| 指标 | 定义 |
|---|---|
| utterance | `(speaker, block, prompt)` 三元组；7 路麦克风是同一话语的重复测量，不重复计数 |
| 时长 | 参考麦克风单路时长之和（`hours_unique_utterances`） |
| 削波比例 | `\|x\| >= 0.999` 的采样占比 |
| SNR 估计 | 25 ms 帧能量的 `p90 − p10` |
| 静音比 | 低于 `p90 − 30 dB` 的帧占比 |
| 电平偏移 | 说话人 RMS 中位数相对全局中位数的偏差，> ±6 dB 记为离群 |
| 严重程度 | 清晰度 `%` 映射：`<25 profound / 25–50 severe / 50–75 moderate / ≥75 mild` |

参数集中在 [configs/audit/day0_audit.yaml](../../configs/audit/day0_audit.yaml)。

---

## 结论摘要

详见 [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md)。要点：

1. **语料**：UASpeech，143,290 wav / 21,382 话语 / 28 说话人（13 对照 + 15 患者）/ 15.48 h。
2. **干净**：0 损坏、0 空文件、0 跨说话人重复、0 克隆通道。
3. **Prompt-Shared**：Jaccard 中位数 1.0，零训练词 = 0 → LOSO 完全可评估。
4. **通道决策**：M2 仅 82.1% 覆盖，M5/M6/M7 为 100% → 评测固定 M5。
5. **电平**：该发布版已峰值归一化，电平分析必须用 RMS（峰值恒为 0 dBFS）。
6. **风险**：受控词表无自然长尾；5 位说话人通道不全；severe 层仅 3 人；221 条 >10 s 尾静音异常。
