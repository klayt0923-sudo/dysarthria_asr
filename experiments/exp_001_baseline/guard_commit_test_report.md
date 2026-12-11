# GUARD COMMIT TEST REPORT — Gate A v1.2

**范围**：`scripts/guard_commit.py`（commit 门禁 v1.2）与本仓库 Index 的隐私 / 体积实测
**轮次**：EXP001 Gate A v1.2（纯 CPU，未开卡）
**结论**：门禁自测 **21/21 通过**；Index **51 blob、最大 133 KB、0 个超 2 MB、0 个真实说话人 ID、0 个主机绝对路径**。

---

## 1. v1.2 的三处加固（A1）

### 1.1 gzip 改为 fail-closed

v1.1 对无法解压的 `.gz` 静默跳过，对解压后过大的文件**截断后照常扫描**。
两者都会让**未被检查的字节**通过门禁。v1.2：

| 情形 | v1.1 | v1.2 |
|---|---|---|
| 损坏 / 无法解压 | 跳过内容扫描 | **`corrupt-gzip` → error，阻断** |
| 解压后 > 64 MB | 截断到 64 MB 继续 | **`gzip-too-large` → error，阻断** |
| 有界解压 | 无（可被压缩炸弹耗尽内存） | 最多解压 `64 MB + 1` 字节，先量后判 |

### 1.2 `dsr_manifest.csv.gz` 退出 gzip 白名单

v1.1 的白名单里同时允许 `dsr_manifest.csv.gz` 与 `dsr_vocab_freq.csv.gz`。
既然逐话语清单已在 v1.1 出库，保留白名单等于给它留了一条回程通道。v1.2 移除，白名单仅剩 `dsr_vocab_freq.csv.gz`。

### 1.3 绝对路径检测扩展且为硬拦截

覆盖根：`/home /Users /root /data /mnt /opt /var /tmp` + Windows 盘符（`C:\`、`D:/`），并能检出**压缩包内部**文本。
`abs-path` 自 v1.1 起即为 `error`，v1.2 只是扩大覆盖面。

**精度处理（避免把仓库相对路径误判为主机路径）**：

1. 每个根后必须至少跟一个路径分量，因此 shell 默认值 `${TMPDIR:-/tmp}/x` 不匹配；
2. 匹配锚定在 token 边界，因此仓库内的 `src/data/build_splits.py` **不会**被读成主机根 `/data/`；
3. `/usr`、`/etc` 有意排除——`#!/usr/bin/env bash` 这类 shebang 无处不在且无害。

> 这三条不是一开始就写对的：初版正则把 `src/data/build_splits.py` 报成 `/data/` 违规，
> 是把门禁跑在自身仓库上才发现的。

---

## 2. 门禁拦截规则（v1.2 全量）

| 规则 | 拦截内容 | 级别 |
|---|---|---|
| `size` | 单 blob > **2 MB** | error |
| `extension` | 音频 / 张量 / 权重 / 压缩包 / 数据库 / 日志 / 私钥 | error |
| `extension` | `*.wav.txt` 等双重后缀伪装 | error |
| `extension` | 不在 `dsr_vocab_freq.csv.gz` 白名单内的 `.gz` | error |
| **`corrupt-gzip`** | **无法解压的 `.gz`** | **error** |
| **`gzip-too-large`** | **解压后 > 64 MB** | **error** |
| `path` | 位于 `data/ checkpoints/ logs/ audio/` 等禁止目录 | error |
| `secrets` | `.env`、私钥文件名、token 形态字符串 | error |
| `identity` | 真实语料说话人 ID（须为 `SPK_xxx`） | error |
| `abs-path` | 主机绝对路径（含压缩包内部） | error |
| `scan-error` | 任何无法完成检查的 blob（fail-closed） | error |

所有判定均基于 **Git Index blob**（`git cat-file blob/size`），即真正会进入历史的字节。

---

## 3. 自测：21 个用例（17 载荷 + 4 Index）

复现：

```bash
python scripts/guard_selftest.py --out <WORK_DIR>/guard_selftest.json
```

### 3.1 A 组：载荷用例（`--paths`，17 项）

| # | 用例 | 期望 | 退出码 | 命中规则 | 结果 |
|---|---|---|---|---|---|
| 1 | 3 MB 纯文本 | block | 1 | `size` | ✅ |
| 2–6 | `.wav` / `.npy` / `.pt` / `.log` / `.pem` | block | 1 | `extension` | ✅ ×5 |
| 7 | `.env` 凭据文件 | block | 1 | `secrets` | ✅ |
| 8 | 嵌入真实说话人 ID | block | 1 | `identity` | ✅ |
| 9 | GitHub token 形态字符串 | block | 1 | `secrets` | ✅ |
| 10 | `evidence.wav.txt` 双重后缀 | block | 1 | `extension` | ✅ |
| 11 | 非白名单 `.csv.gz` | block | 1 | `extension` | ✅ |
| 12 | `/home/…` 路径 | block | 1 | `abs-path` | ✅ |
| **13** | **`/root/…` 等扩展根** | block | 1 | `abs-path` | ✅ |
| **14** | **Windows 盘符路径** | block | 1 | `abs-path` | ✅ |
| **15** | **损坏 gzip（allowlist 名）** | block | 1 | **`corrupt-gzip`** | ✅ |
| **16** | **解压 65 MB 的 gzip** | block | 1 | **`gzip-too-large`** | ✅ |
| 17 | 干净 Markdown | **allow** | **0** | — | ✅ |

> 用例 15/16 特意使用**白名单文件名**，否则「非白名单 `.gz`」规则会先命中，掩盖被测规则。
> 用例 16 的压缩包仅约 65 KB（2 MB 体积检查通过），只有**按解压后体积**判断才能拦住。

### 3.2 B 组：Index 用例（4 项）

在一次性临时仓库中制造工作区与暂存区不一致：

| # | 用例 | 期望 | 退出码 | 结果 |
|---|---|---|---|---|
| 18 | 工作区干净、暂存 blob 脏 → 阻断 | block | 1 | ✅ |
| 19 | 工作区脏、暂存 blob 干净 → 放行 | allow | **0** | ✅ |
| 20 | 暂存 blob 含主机绝对路径 → 阻断 | block | 1 | ✅ |
| 21 | 暂存 blob 干净 | allow | **0** | ✅ |

用例 18/19 是一对**互为镜像**的测试：只有真正读取 index 的门禁才能同时通过。
测试所用的说话人 ID 与主机路径均在**运行时字符串拼接生成**——写成字面量会让自测脚本自己被门禁拦下。

---

## 4. 仓库 Index 实测

测量时 Index 含 **51** 个 blob（本报告加入后为 **52**）。

### 4.1 体积合规

| 指标 | 值 | 判定 |
|---|---|---|
| 跟踪 blob 数 | 51（+1 = 本报告） | — |
| 内容总字节 | 657,407（≈ 0.63 MB） | — |
| **最大单 blob** | **136,472 B（133 KB）** | ✅ 占 2 MB 上限 **6.5%** |
| 超过 1 MB 的 blob | **0** | ✅ |
| 超过 2 MB 的 blob | **0** | ✅ |

最大 5 个 blob：

| 文件 | 字节 |
|---|---|
| `experiments/exp_001_baseline/normalizer_collision_audit.json` | 136,472 |
| `experiments/exp_001_baseline/split_validation.json` | 40,218 |
| `experiments/exp_000_data_audit/dsr_data_audit.json` | 39,847 |
| `experiments/exp_001_baseline/loso_15fold.csv` | 34,141 |
| `src/audits/report.py` | 32,444 |

> **v1.1 → v1.2**：总字节 598,225 → **657,407**（+10%，新增 A2/A3 产物与 v1.2 规格书），
> 但最大 blob 仍为 133 KB，2 MB 红线无风险。
> **相对 v1.0**（2,102,988 B / 最大 1.51 MB）已缩减 **69%** / **91%**。

### 4.2 隐私合规

| 检查 | 结果 |
|---|---|
| 真实说话人 ID | **0** |
| 凭据形态字符串 | **0** |
| **主机绝对路径（含压缩包内部）** | **0** |
| 禁止后缀 / 禁止目录 / 非白名单 `.gz` | **0** |
| 损坏或超限 `.gz` | **0** |

```
$ python scripts/guard_commit.py --all
[guard] PASS — 0 errors, 0 warning(s). Index is privacy-clean; safe to commit.
```

### 4.3 数据最小化（A4）

| 文件 | 处置 | 实测校验 |
|---|---|---|
| `dsr_manifest.csv.gz` | `git rm --cached` + `.gitignore` + **移出 gzip 白名单** | 本地仍在，`git check-ignore` 命中 |
| `DATA_AUDIT_REPORT.md` | 公开版**脱敏重生成** | §2.3 表格 7 列，无「清晰度 / 诊断」列 |
| `dsr_data_audit.json` | 公开版**脱敏重生成** | `per_speaker` 仅 8 键；`by_etiology` 仅人数、无说话人列表 |
| 未脱敏原始档案 | 仓库外 `<EXTERNAL_DSR_WORK_DIR>/archive_day0_internal/`，`chmod a-w` | 不入库 |
| `dsr_speaker_summary.csv` / `loso_15fold.csv` | 仅 `spk_anon` / `cohort` / `severity_band` / 角色 / 计数 | 无临床字段 |
| `predictions*.jsonl.gz` | `.gitignore` 拦截 | 规则已存在 |

结构校验结果：公开 JSON 中 `intelligibility_pct` / `diagnosis` / `motor_control` **键出现 0 次**。

---

## 5. 门禁自身的缺陷史（不掩饰）

| 版本 | 缺陷 | 后果 |
|---|---|---|
| v1.0 | 说话人 ID 正则把 `_` 当词边界 | **隐私漏检**：语料文件名里的 ID 全部漏过 |
| v1.0 | 跨盘符 `os.path.relpath` 抛 `ValueError` | 门禁崩溃，CI 中可能被误读为通过 |
| v1.0 | 损坏 gzip 抛 `zlib.error`（非 `OSError`） | 内容扫描打挂整个门禁 |
| v1.1 | 扫描工作区而非 index | 既误拦干净提交，也放过脏提交 |
| **v1.2** | **损坏 gzip 跳过、超大 gzip 截断放行** | **未检查的字节进入历史** |
| **v1.2** | **绝对路径正则误报 `src/data/…`** | 是把门禁跑在自身仓库上才发现的假阳性 |

v1.2 之后门禁为 **fail-closed**：任何无法检查的 blob 产生 `scan-error` 并阻断。

---

## 6. 已知局限

1. **`identity` 依赖模式匹配**：覆盖 `C[FM]\d{2}` / `[FM]\d{2}` 形态，无法识别被改写、加空格或分片的 ID。
2. **不检查 Git 历史**：历史中曾提交的敏感文件不会被发现（见 SPEC v1.2 §10.2）。
3. **非文本二进制不扫描内容**：除白名单 `.gz` 会解压后按文本扫描外，其余只做后缀 / 体积检查。
4. **submodule gitlink 只告警**：`mode 160000` 无内容可扫。
5. **`.gz` 之外的压缩格式**（`.xz`、`.bz2`、`.zst`）直接按扩展名阻断，不做内容扫描。

---

## 7. 结论

- 合成违规 **21/21** 正确拦截，干净样本**不误报**。
- 镜像回归对（18/19）证明门禁**确实在读 index**。
- gzip 两条 fail-closed 规则各有专门的绕过式用例（白名单名 + 小体积大解压）。
- 本仓库真实 Index **0 error / 0 warning**，总量 0.63 MB。
- **Gate A v1.2 第 A1 项与第 A4 项通过。**
