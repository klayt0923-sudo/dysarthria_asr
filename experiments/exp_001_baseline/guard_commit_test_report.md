# GUARD COMMIT TEST REPORT — Gate A v1.1

**范围**：`scripts/guard_commit.py`（commit 门禁 v1.1）与本仓库 Index 的隐私 / 体积实测
**轮次**：EXP001 Gate A v1.1（纯 CPU，未开卡）
**结论**：门禁自测 **17/17 通过**；Index **47 blob、最大 136 KB、0 个超 2 MB、0 个真实说话人 ID、0 个绝对路径**。

---

## 1. v1.1 的两处结构性修正

### 1.1 从「扫描工作区」改为「扫描 Git Index Blob」

v1.0 直接读工作区文件（`os.path.getsize` / `open`）。这是**错误的对象**：
`git commit` 写入的是 **index**，二者可以不一致——暂存后又改回、`git add -p`、
构建步骤在 `git add` 之后重写了文件……一个只看工作区的门禁**既会误拦干净提交，也会放过脏提交**。

v1.1 的每个字节都通过 Git 对象库读取：

```bash
git ls-files -s -z                    # rel_path, blob oid, mode
git cat-file -s <oid>                 # 即将入库的真实字节数
git cat-file blob <oid>               # 即将入库的真实内容
```

体积、后缀、目录、说话人 ID、密钥、gzip 解压内容、绝对路径**全部基于 staged blob** 判定。

### 1.2 `abs-path` 从 warning 升级为 hard error

主机路径（家目录、挂载卷、Windows 盘符）不得出现在公开仓库中。命中即阻断提交，返回非零退出码。

---

## 2. 门禁拦截规则（v1.1）

| 规则 | 拦截内容 | 级别 |
|---|---|---|
| `size` | 单 blob > **2 MB** | error |
| `extension` | 音频 / 张量 / 权重 / 压缩包 / 数据库 / 日志 / 私钥 | error |
| `extension` | `*.wav.txt` 等双重后缀伪装 | error |
| `extension` | 不在 `dsr_manifest.csv.gz`、`dsr_vocab_freq.csv.gz` 白名单内的 `.gz` | error |
| `path` | 位于 `data/ datasets/ checkpoints/ logs/ audio/ runs/` 等目录 | error |
| `secrets` | `.env`、私钥文件名；正文中的 `ghp_` / `github_pat_` / AKIA / 私钥头 / `password=` | error |
| `identity` | 正文中的真实语料说话人 ID（须为 `SPK_xxx`） | error |
| **`abs-path`** | **正文中的绝对主机路径** | **error（v1.1 升级）** |
| `scan-error` | 任何无法完成检查的 blob（fail-closed） | error |

---

## 3. 自测：17 个用例

复现：

```bash
python scripts/guard_selftest.py --out /tmp/guard_selftest.json
```

### 3.1 A 组：载荷用例（`--paths`，13 项）

| # | 用例 | 期望 | 退出码 | 命中规则 | 结果 |
|---|---|---|---|---|---|
| 1 | 3 MB 纯文本 | block | 1 | `size` | ✅ |
| 2 | 合成 `.wav` | block | 1 | `extension` | ✅ |
| 3 | 合成 `.npy` | block | 1 | `extension` | ✅ |
| 4 | 合成 `.pt` | block | 1 | `extension` | ✅ |
| 5 | 合成 `.log` | block | 1 | `extension` | ✅ |
| 6 | 合成 `.pem` | block | 1 | `extension` | ✅ |
| 7 | `.env` 凭据文件 | block | 1 | `secrets` | ✅ |
| 8 | 清单中嵌入真实说话人 ID | block | 1 | `identity` | ✅ |
| 9 | GitHub token 形态字符串 | block | 1 | `secrets` | ✅ |
| 10 | `evidence.wav.txt` 双重后缀 | block | 1 | `extension` | ✅ |
| 11 | 非白名单 `.csv.gz` | block | 1 | `extension` | ✅ |
| 12 | **绝对主机路径** | block | 1 | `abs-path` | ✅ |
| 13 | 干净 Markdown | **allow** | **0** | — | ✅ |

### 3.2 B 组：Index 用例（默认模式，4 项）—— **本轮 BLOCKER 1 的核心**

在一次性临时仓库中构造工作区与暂存区不一致的场景：

| # | 用例 | 期望 | 退出码 | 结果 |
|---|---|---|---|---|
| 14 | **工作区干净、暂存 blob 含违规内容 → 必须阻断** | block | 1 | ✅ |
| 15 | **工作区含违规内容、暂存 blob 干净 → 必须放行** | allow | **0** | ✅ |
| 16 | **暂存 blob 含绝对主机路径 → 必须硬拦截** | block | 1 | ✅ |
| 17 | 暂存 blob 干净（假阳性检查） | allow | **0** | ✅ |

用例 14/15 是一对**互为镜像**的测试：只有真正读取 index 的门禁才能同时通过这两项。
v1.0 只能通过其中一项。

> 测试用的说话人 ID 与主机路径均在**运行时字符串拼接生成**——若写成字面量，本自测脚本自身就会被门禁拦下。

---

## 4. 仓库 Index 实测

测量时 Index 含 **47** 个 blob（本报告加入后为 **48**）。

### 4.1 体积合规

| 指标 | 值 | 判定 |
|---|---|---|
| 跟踪 blob 数 | 47（+1 = 本报告） | — |
| 内容总字节 | 598,225（≈ 0.57 MB） | — |
| **最大单 blob** | **136,472 B（133 KB）** | ✅ 仅占 2 MB 上限的 **6.5%** |
| 超过 1 MB 的 blob | **0** | ✅ |
| 超过 2 MB 的 blob | **0** | ✅ |

最大的 5 个 blob：

| 文件 | 字节 | 说明 |
|---|---|---|
| `experiments/exp_001_baseline/normalizer_collision_audit.json` | 136,472 | 449 条归一化映射 |
| `experiments/exp_000_data_audit/dsr_data_audit.json` | 42,510 | 机器可读审计 |
| `experiments/exp_001_baseline/split_validation.json` | 37,377 | 110 项校验 |
| `experiments/exp_001_baseline/loso_15fold.csv` | 34,141 | 420 行切分表 |
| `src/audits/report.py` | 30,225 | 报告生成器 |

> **v1.0 → v1.1 体积变化**：总量从 **2,102,988 B 降到 598,225 B（−72%）**，
> 原因是逐话语清单（1.58 MB）已移出索引并加入 `.gitignore`。
> 最大 blob 从 1.51 MB（占额度 75.4%）降到 133 KB（占 6.5%），2 MB 红线不再有卡死风险。

### 4.2 隐私合规

| 检查 | 结果 |
|---|---|
| 真实说话人 ID（`identity`） | **0** |
| 凭据形态字符串（`secrets`） | **0** |
| **绝对主机路径（`abs-path`，现为 error）** | **0** |
| 禁止后缀 | **0** |
| 禁止目录 | **0** |
| 非白名单 `.gz` | **0** |

```
$ python scripts/guard_commit.py --all
[guard] PASS — 0 errors, 0 warning(s). Index is privacy-clean; safe to commit.
```

### 4.3 数据最小化（v1.1）

| 文件 | 处置 | 验证 |
|---|---|---|
| `dsr_manifest.csv.gz` | `git rm --cached` + `.gitignore` | 本地仍在，`git check-ignore` 命中 |
| `dsr_speaker_summary.csv` | 剔除 `diagnosis` / `motor_control` / `intelligibility_pct` | 列名断言为 False |
| `loso_15fold.csv` | 同上，仅留 `spk_anon` / `cohort` / `severity_band` / 角色 / 计数 | 同上 |
| `predictions*.jsonl.gz` | `.gitignore` 拦截 | 规则已存在 |

### 4.4 本报告自身

本报告计入后 Index 为 **48** 个 blob；再次执行 `--all` 仍为 0 error / 0 warning。

---

## 5. 门禁自身的缺陷史（不掩饰）

自测的价值不是证明「门禁是对的」，而是先证明「门禁曾经是错的」。

| 版本 | 缺陷 | 后果 |
|---|---|---|
| v1.0 | 说话人 ID 正则把 `_` 当词边界 | **真实的隐私漏检**：语料文件名（`<id>_B1_CW7_M3.wav`）里的 ID 全部漏过 |
| v1.0 | 跨盘符 `os.path.relpath` 抛 `ValueError` | 门禁崩溃，CI 场景下可能被误当成通过 |
| v1.0 | 损坏 gzip 抛 `zlib.error`（非 `OSError`） | 内容扫描打挂整个门禁 |
| **v1.1** | **扫描工作区而非 index** | **会同时误拦干净提交、放过脏提交**（本轮 BLOCKER 1） |

v1.1 修复后为 **fail-closed**：任何无法检查的 blob 产生 `scan-error` 并阻断，而不是静默跳过。

---

## 6. 已知局限

1. **`identity` 依赖模式匹配**：覆盖 `C[FM]\d{2}` / `[FM]\d{2}` 形态，但无法识别被改写、加空格或分片的 ID。
   产物生成侧仍强制只使用 `SPK_xxx`；门禁是第二道防线，不是唯一防线。
2. **不检查 Git 历史**：历史中曾提交过的敏感文件不会被发现，需 `git filter-repo` 级别运维。
3. **二进制内容不扫描**：除白名单 `.gz` 会解压后按文本扫描外，其它二进制只做后缀 / 体积检查。
4. **submodule gitlink 只告警**：`mode 160000` 无内容可扫。

---

## 7. 结论

- 门禁在合成违规上 **17/17** 正确拦截，在干净样本上 **不误报**。
- 关键回归测试（14/15 镜像对）证明门禁**确实在读 index**，而非工作区。
- 本仓库真实 Index **0 error / 0 warning**，总量降至 0.57 MB。
- **Gate A v1.1 第 1 项与第 10 项通过。**
