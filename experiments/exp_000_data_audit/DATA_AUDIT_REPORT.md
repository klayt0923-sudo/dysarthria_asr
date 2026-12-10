# DATA AUDIT REPORT — Day-0 构音障碍语料全景侦察

- **数据集**: UASpeech (Universal Access Speech)（isolated word recognition，en-US）
- **音频变体**: `audio/noisereduce (noisereduce-cleaned release)`
- **生成时间**: 2026-12-10T16:37:28+08:00
- **执行环境**: 纯 CPU（`CUDA_VISIBLE_DEVICES=""`），Python 3.9.25，numpy 1.26.4，pandas 2.3.3，soundfile 0.13.1
- **审计脚本**: `python -m src.audits.run_all --data-root <root> --scan <scan.jsonl> --out-dir experiments/exp_000_data_audit`
- **数据根目录（本地，不入库）**: `UASpeech` ＋ 控制组补充目录 `noisereduce`

> 本报告与 `dsr_data_audit.json` 同源；所有数字均可由 `experiments/exp_000_data_audit/run_audit.sh` 重新计算。

## 0. 核心结论（TL;DR）

- 语料为 **UASpeech (Universal Access Speech)**，任务是 **isolated word recognition**，有效语音 15.48 h / 21,382 条话语 / 28 位说话人（control 13 + dysarthric 15）。
- ✅ **无跨说话人重复音频**，SHA256 层面干净，不存在「换个人就重复」的硬泄漏。
- ✅ **7 路麦克风互相独立**（无克隆通道）；但 mic 是重复测量通道，评测只能取一路，否则同一条话语会被重复计分。
- ✅ **Prompt-Shared**（pairwise Jaccard 中位数 1.0）：所有说话人读同一套固定词表 → LOSO 评测中「测试词在训练集出现过」有保障，但这也意味着**零训练词风险为 0**，模型考核的是「新说话人 × 旧词表」的泛化。
- ✅ 无单说话人独占词，词表在说话人间完全共享。
- ✅ 各说话人 RMS 电平一致（无 ±6.0 dB 以上离群），设备偏移风险低。注意：该发布版已做**峰值归一化**，因此该结论只能用 RMS 电平得出，不能看峰值。
- ⚠️ **通道覆盖不全**：M2, M3, M4, M8 无法覆盖全部话语（最差的 M2 仅覆盖 82.1%）。评测参考麦克风必须固定为 100% 覆盖的通道，否则评测集会因通道缺失而缩水。
- ⚠️ **重度层样本偏少**：severe 各仅 3 位说话人，分层 CER 的置信区间会很宽，必须用配对 Bootstrap 而不是点估计下结论。
- ⚠️ **提示词覆盖不全**：2 位说话人未录满 765 个提示词（SPK_012(-14), SPK_027(-24)），评测需按词表交集对齐。

## 1. 数据集基本盘

| 指标 | 值 |
|---|---|
| 音频文件总数（wav） | 143,290 |
| 可解码文件 | 143,290 |
| 解码/解析失败 | 0 |
| 被跳过的 macOS 资源叉 (`._*`) | 8 |
| 独立话语数（utterance，7 麦克风折叠后） | 21,382 |
| 总字节 | 11.53 GB |
| **去重后有效语音时长** | 15.48 h |
| （含 7 路麦克风重复计数的时长） | 100.015 h |
| 采样率 / 位深 / 声道 | [16000] / ['PCM_16'] / mono |

**单条话语时长分布**（秒，n=21,382）：min=1.032 / median=2.084 / p90=4.104 / **p99=10.128** / max=56.929 / mean=2.606

> `max` 远高于 p99 的少数样本是**尾静音过长**的录制异常（孤立词不该有几十秒），训练前需按时长阈值裁尾或剔除；具体样本见 `dsr_manifest.csv.gz` 中 `dur_s` 最大的若干 `utt_id`。

| 异常类型 | 数量 | 判定 |
|---|---|---|
| 0 字节文件 | 0 | ✅ 无 |
| 无法解码 | 0 | ✅ 无 |
| 文件名不合规 | 0 | ✅ 无 |
| 过短 (<0.2 s) | 0 | ✅ 无 |
| 过长 (>10 s，孤立词不应出现) | 221 | ⚠️ 疑似尾静音/录制异常，见上方时长说明 |
| 全静音 | 0 | ✅ 无 |
| 削波比例 >0.001 | 0 | ✅ 无 |

**分块**（block，录音批次）：{'B1': 7129, 'B2': 7137, 'B3': 7116}

**麦克风文件数**：{'2': 17555, '3': 21126, '4': 19851, '5': 21381, '6': 21381, '7': 21381, '8': 20615}

**提示词类型分布**（话语数）：{'common_word': 8395, 'uncommon_word': 8389, 'letter': 2184, 'command_word': 1574, 'digit': 840}

## 2. 说话人与临床分层

| 分层 | 说话人数 | 话语数 | 文件数 | 时长 (h) |
|---|---|---|---|---|
| control | 13 | 9,945 | 69,615 | 4.859 |
| dysarthric | 15 | 11,437 | 73,675 | 10.62 |
| **合计** | 28 |  |  |  |

带明确清晰度（intelligibility）评分的说话人：**15** / 其余说话人为无临床评分的对照组，或原语料中已撤除录音（未授权再分发 / 数据缺失）因而无音频、仅有元数据的个体——后者已全部排除在音频统计之外。

### 2.1 严重程度分层（按 intelligibility % 映射）

映射规则：`<25% → profound`，`25–50% → severe`，`50–75% → moderate`，`≥75% → mild`。该切点与语料自带的 very low / low / mid / high 评语一一对应。

| 严重程度 | 说话人数 | 话语数 | 时长 (h) | 说话人 |
|---|---|---|---|---|
| control | 13 | 9,945 | 4.859 | SPK_001, SPK_002, SPK_008, SPK_009, SPK_010, SPK_011, SPK_014, SPK_015, SPK_016, SPK_018, SPK_021, SPK_024, SPK_028 |
| mild | 5 | 3,825 | 2.692 | SPK_003, SPK_004, SPK_005, SPK_017, SPK_019 |
| moderate | 3 | 2,281 | 2.07 | SPK_006, SPK_012, SPK_023 |
| profound | 4 | 3,036 | 3.736 | SPK_013, SPK_020, SPK_025, SPK_027 |
| severe | 3 | 2,295 | 2.122 | SPK_007, SPK_022, SPK_026 |

### 2.2 病因/运动障碍类型

| 诊断 | 说话人数 | 说话人 |
|---|---|---|
| Athetoid | 1 | SPK_006 |
| Athetoid (or mixed) | 1 | SPK_012 |
| Mixed | 1 | SPK_020 |
| Not sure | 1 | SPK_005 |
| Spastic | 11 | SPK_003, SPK_004, SPK_007, SPK_013, SPK_017, SPK_019, SPK_022, SPK_023, SPK_025, SPK_026, SPK_027 |
| n/a | 13 | SPK_001, SPK_002, SPK_008, SPK_009, SPK_010, SPK_011, SPK_014, SPK_015, SPK_016, SPK_018, SPK_021, SPK_024, SPK_028 |

### 2.3 逐说话人明细

| SPK | cohort | 话语数 | 文件数 | 平均通道数 | 时长(h) | 严重程度 | 清晰度% | 诊断 |
|---|---|---|---|---|---|---|---|---|
| SPK_001 | control | 765 | 5,355 | 7.0 | 0.337 | control | — | — |
| SPK_002 | control | 765 | 5,355 | 7.0 | 0.372 | control | — | — |
| SPK_008 | control | 765 | 5,355 | 7.0 | 0.411 | control | — | — |
| SPK_009 | control | 765 | 5,355 | 7.0 | 0.439 | control | — | — |
| SPK_010 | control | 765 | 5,355 | 7.0 | 0.329 | control | — | — |
| SPK_011 | control | 765 | 5,355 | 7.0 | 0.366 | control | — | — |
| SPK_014 | control | 765 | 5,355 | 7.0 | 0.407 | control | — | — |
| SPK_015 | control | 765 | 5,355 | 7.0 | 0.308 | control | — | — |
| SPK_016 | control | 765 | 5,355 | 7.0 | 0.386 | control | — | — |
| SPK_018 | control | 765 | 5,355 | 7.0 | 0.385 | control | — | — |
| SPK_021 | control | 765 | 5,355 | 7.0 | 0.413 | control | — | — |
| SPK_024 | control | 765 | 5,355 | 7.0 | 0.374 | control | — | — |
| SPK_028 | control | 765 | 5,355 | 7.0 | 0.332 | control | — | — |
| SPK_003 | dysarthric | 765 | 5,355 | 7.0 | 0.564 | mild | 93.0 | Spastic |
| SPK_004 | dysarthric | 765 | 5,355 | 7.0 | 0.603 | mild | 86.0 | Spastic |
| SPK_005 | dysarthric | 765 | 5,355 | 7.0 | 0.502 | mild | 93.0 | Not sure |
| SPK_006 | dysarthric | 765 | 4,590 | 6.0 | 0.833 | moderate | 62.0 | Athetoid |
| SPK_007 | dysarthric | 765 | 5,355 | 7.0 | 1.001 | severe | 29.0 | Spastic |
| SPK_012 | dysarthric | 751 | 5,251 | 6.99 | 0.597 | moderate | 62.0 | Athetoid (or mixed) |
| SPK_013 | dysarthric | 765 | 2,805 | 3.67 | 1.503 | profound | 15.0 | Spastic |
| SPK_017 | dysarthric | 765 | 5,355 | 7.0 | 0.49 | mild | 90.4 | Spastic |
| SPK_019 | dysarthric | 765 | 5,355 | 7.0 | 0.533 | mild | 95.0 | Spastic |
| SPK_020 | dysarthric | 765 | 4,590 | 6.0 | 0.934 | profound | 7.4 | Mixed |
| SPK_022 | dysarthric | 765 | 5,355 | 7.0 | 0.635 | severe | 28.0 | Spastic |
| SPK_023 | dysarthric | 765 | 5,355 | 7.0 | 0.64 | moderate | 58.0 | Spastic |
| SPK_025 | dysarthric | 765 | 3,825 | 5.0 | 0.532 | profound | 2.0 | Spastic |
| SPK_026 | dysarthric | 765 | 4,590 | 6.0 | 0.486 | severe | 43.0 | Spastic |
| SPK_027 | dysarthric | 741 | 5,184 | 7.0 | 0.767 | profound | 6.0 | Spastic |

> **通道不全的说话人**（平均可用麦克风数 < 6.5，即大量话语缺少部分通道）：SPK_006(6.0)、SPK_013(3.67)、SPK_020(6.0)、SPK_025(5.0)、SPK_026(6.0)。这些说话人若按「7 通道」口径统计会高估数据量，做通道增广时需按下标对齐、缺失通道不得补零后当作真实通道。

**覆盖率缺口**（相对 765 个标准提示词）：

| SPK | 实有话语 | 应有 | 缺失 |
|---|---|---|---|
| SPK_012 | 751 | 765 | 14 |
| SPK_027 | 741 | 765 | 24 |

## 3. 文本标注与长尾词表

- 标注粒度：**孤立词（isolated word）**，每条话语一个词；提示词码 455 个，去重后正交词形 **449** 个。
- 子表构成：digits 10 / letters 26 / command words 19 / common words 100 / uncommon words 300（每个 block 100，B1/B2/B3 各 100）；common+digit+letter+command 每 block 复读一次，共 3 次。
- 话语 token 数：21,382
- 词表大小 449，覆盖 80% token 只需前 **296** 个高频词；top-20 词占全部 token 的 **7.9%**。

### 3.1 频次长尾分布

| 频次区间 | 词数 | token 占比 |
|---|---|---|
| freq_1 | 0 | 0.00% |
| freq_2 | 0 | 0.00% |
| freq_3_9 | 0 | 0.00% |
| freq_10_99 | 449 | 100.00% |
| freq_100_plus | 0 | 0.00% |

> **重要修正：这是一份受控词表，不是自然语料。** 由于每位说话人都必须读完每一个提示词，词频分布**在设计上就是窄分布**——经典的 Zipf 长尾（`n=1–2` 稀有词）在本语料中**结构上不存在**（当前各区间词数：{'freq_1': 0, 'freq_2': 0, 'freq_3_9': 0, 'freq_10_99': 449, 'freq_100_plus': 0}）。真正需要担心长尾的地方是：① `uncommon_word` 每 block 只读 1 次（token 量约为 `common_word` 的 1/3）；② 说话人覆盖缺口造成的词级缺样本；③ 词长与音素复杂度（如 `naturalization` 这类 15 字母词）。EXP001 的分桶分析应按 **prompt_kind + 词长**，而不是按经验频次。

- 单说话人独占词：**0** 个（0 表示语料是 Prompt-Shared，所有词在所有说话人间共享）
- **LOSO 零训练词风险**：留一说话人时，测试说话人说出而训练集完全没有的词——有风险的说话人 **0** 个；即**无零训练词**，LOSO 在词覆盖层面完全可评估

- 字符集：eoatirhsnludcwmbpgyfvkjxzq
- 词长：min=1 / mean=6.44 / max=15

## 4. 防泄漏与防捷径审计

### 4.1 精确哈希（SHA256）重复

| 指标 | 值 |
|---|---|
| 参与哈希的文件数 | 143,290 |
| 唯一 SHA256 | 143,290 |
| 重复组数 | 0 |
| 冗余文件数 | 0 |
| **跨说话人重复组** | 0 |
| 同说话人内重复组 | 0 |

✅ 未发现跨说话人重复音频文件。

### 4.2 通道（麦克风）完整性

| 指标 | 值 |
|---|---|
| 话语数 | 21,382 |
| 应有通道数/话语 | 7 |
| 每话语实测麦克风数分布 | {'2': 1, '3': 255, '4': 510, '5': 766, '6': 2297, '7': 17553} |
| 缺至少一路麦克风的话语数 | 3,829 |
| **克隆通道（不同 mic 字节完全相同）** | 0 |

**逐通道话语覆盖率**（决定评测该固定用哪一路）：

| mic | 覆盖话语数 | 覆盖率 | 可用作评测参考通道 |
|---|---|---|---|
| 2 | 17,555 | 82.1% | ❌ |
| 3 | 21,126 | 98.8% | ❌ |
| 4 | 19,851 | 92.84% | ❌ |
| 5 | 21,381 | 100.0% | ✅ |
| 6 | 21,381 | 100.0% | ✅ |
| 7 | 21,381 | 100.0% | ✅ |
| 8 | 20,615 | 96.41% | ❌ |

> **参考麦克风决策**：仅 M5, M6, M7 覆盖全部话语。评测固定取 **M5**（manifest 内 `ref_mic` 列已落库）；若坚持用 M2，将直接丢失约 17.9% 的话语，必须在规格书中声明。

✅ 7 路麦克风彼此独立，未发现通道级复制。

### 4.3 跨说话人文本重叠度

| 指标 | 值 |
|---|---|
| 判定 | **prompt_shared** |
| 说话人对数 | 378 |
| pairwise Jaccard min / median / max | 0.9503 / 1.0 / 1.0 |
| Jaccard < 0.9 的说话人对数 | 0 |

重叠度最低的说话人对：

| Jaccard | 说话人 A | 说话人 B |
|---|---|---|
| 0.9503 | SPK_012 | SPK_027 |
| 0.9686 | SPK_001 | SPK_027 |
| 0.9686 | SPK_002 | SPK_027 |
| 0.9686 | SPK_003 | SPK_027 |
| 0.9686 | SPK_004 | SPK_027 |
| 0.9686 | SPK_005 | SPK_027 |

### 4.4 `group_id` 隔离规则（预登记）

- 说话人组数：**28**；(说话人, block) 会话数：**84**
- **`group_id = spk_anon`**：任何训练/验证/测试切分必须以说话人为不可分割单位；同一说话人的全部 block、全部麦克风必须落在同一折。
- **`session_id = spk_anon + block`**：录音批次。若做通道/批次鲁棒性对照，必须整批留出，禁止同一 session 同时出现在训练与测试。
- **`mic_id ∈ {2..8}`**：属重复测量通道而非独立样本。评测只取一路参考麦克风（`ref_mic` 列；M5/M6/M7 三者均有 100% 覆盖，协议固定取 M5），其余通道**仅可用于训练期增广**，绝不可泄漏进测试集打分。

## 5. 基础声学异常扫描

⚠️ **该发布版已做峰值归一化**：89.8% 的文件峰值精确落在 0 dBFS。因此**峰值电平不能用来判断录音增益差异**（所有人都是 0），本节电平一律使用 **RMS 电平**（`rms_dbfs`）。

全局 RMS 电平中位数：**-20.4 dBFS**。统计口径说明：the noisereduce release gates the noise floor, so snr_db is an upper bound and silence_ratio is inflated relative to raw audio; compare speakers with each other, not in absolute terms

| cohort | 话语数 | RMS 中位数(dBFS) | SNR 中位数(dB) | 静音比中位数 | 削波均值 |
|---|---|---|---|---|---|
| control | 9945 | -20.83 | 43.24 | 0.4816 | 6e-05 |
| dysarthric | 11437 | -19.97 | 48.63 | 0.6297 | 3.9e-05 |

| 严重程度 | 话语数 | RMS 中位数(dBFS) | SNR 中位数(dB) | 静音比中位数 |
|---|---|---|---|---|
| control | 9945 | -20.83 | 43.24 | 0.4816 |
| mild | 3825 | -21.39 | 49.07 | 0.6897 |
| moderate | 2281 | -19.52 | 47.26 | 0.6089 |
| profound | 3036 | -18.71 | 49.0 | 0.6023 |
| severe | 2295 | -19.83 | 48.93 | 0.5697 |

### 5.1 逐说话人电平偏移（设备/环境偏移排查）

| SPK | cohort | 严重程度 | RMS 中位数(dBFS) | Δ vs 全局(dB) | SNR 中位数 | 越界 |
|---|---|---|---|---|---|---|
| SPK_020 | dysarthric | profound | -17.56 | 2.84 | 44.02 | ok |
| SPK_023 | dysarthric | moderate | -17.59 | 2.81 | 47.53 | ok |
| SPK_021 | control | control | -17.65 | 2.75 | 42.29 | ok |
| SPK_005 | dysarthric | mild | -22.62 | -2.22 | 50.75 | ok |
| SPK_027 | dysarthric | profound | -18.44 | 1.96 | 54.47 | ok |
| SPK_025 | dysarthric | profound | -18.46 | 1.94 | 50.61 | ok |
| SPK_019 | dysarthric | mild | -22.3 | -1.9 | 50.97 | ok |
| SPK_017 | dysarthric | mild | -22.2 | -1.8 | 45.15 | ok |
| SPK_010 | control | control | -22.15 | -1.75 | 45.81 | ok |
| SPK_002 | control | control | -22.14 | -1.74 | 38.95 | ok |
| SPK_022 | dysarthric | severe | -18.94 | 1.46 | 56.44 | ok |
| SPK_014 | control | control | -19.16 | 1.24 | 43.26 | ok |
| SPK_011 | control | control | -21.62 | -1.22 | 45.25 | ok |
| SPK_007 | dysarthric | severe | -21.61 | -1.21 | 46.45 | ok |
| SPK_004 | dysarthric | mild | -19.38 | 1.02 | 51.88 | ok |
| SPK_001 | control | control | -21.39 | -0.99 | 37.39 | ok |
| SPK_026 | dysarthric | severe | -19.49 | 0.91 | 46.1 | ok |
| SPK_018 | control | control | -21.22 | -0.82 | 41.74 | ok |
| SPK_024 | control | control | -19.69 | 0.71 | 39.39 | ok |
| SPK_013 | dysarthric | profound | -21.05 | -0.65 | 47.13 | ok |
| SPK_015 | control | control | -21.04 | -0.64 | 45.31 | ok |
| SPK_016 | control | control | -21.02 | -0.62 | 49.81 | ok |
| SPK_008 | control | control | -20.97 | -0.57 | 42.14 | ok |
| SPK_009 | control | control | -20.96 | -0.56 | 44.17 | ok |
| SPK_003 | dysarthric | mild | -20.85 | -0.45 | 47.3 | ok |
| SPK_028 | control | control | -20.79 | -0.39 | 46.44 | ok |
| SPK_006 | dysarthric | moderate | -20.31 | 0.09 | 46.23 | ok |
| SPK_012 | dysarthric | moderate | -20.34 | 0.06 | 48.24 | ok |

超过 ±6.0 dB 电平偏移的说话人：**无**。

## 6. 可复现性与仓库状态

- **platform**: Linux-6.8.0-149-generic-x86_64-with-glibc2.35
- **gpu_used**: False
- **scan_file**: scan_full.jsonl
- **git_commit_at_audit**: 8cf19cb59c3a6d0bf5ec01ade41d649700a80b93
- **elapsed_s**: 14.9

## 7. 对 EXP001 的输入约束（建议）

- **LOSO 协议**：以 28 位说话人为折，`group_id=spk_anon`；每折 1 位测试说话人，其余全部训练。报告宏平均 + 每位说话人单独 CER。
- **评测只用一路参考麦克风**（M5，唯一 100% 覆盖的通道；见 §4.2），M2–M4/M6–M8 仅用于训练期通道增广；若要做通道鲁棒性实验，整路留出（hold out 整个 mic 索引）。
- **统一响度归一化**（RMS 归一到固定 dBFS）后再比较说话人——该发布版已峰值归一化，峰值归一化是无效操作，必须用 RMS/LUFS，并在消融中验证归一化前后 CER 差异。
- **词表规模小**（449 词 / 21,382 token）：从头训练不可行，EXP001 必须以预训练语音主干（Whisper / wav2vec2 / HuBERT）为基线。
- **统计口径**：所有 CER/WER 配 **paired bootstrap 95% CI**（按 utterance 重采样，1000 次以上），并报告分严重程度层的 CER。
- **数据切分产物**：`configs/splits/` 下只存纯文本 fold 列表（spk_anon + utt_id），不入库任何音频/特征。
- **Bad Case 分析**：按 `prompt_kind`（uncommon > common > command/letter/digit）与词长分桶，定位长尾词退化。

---
*本报告由 `src/audits/report.py` 生成，不含任何原始音频、特征缓存或说话人真实身份。*
