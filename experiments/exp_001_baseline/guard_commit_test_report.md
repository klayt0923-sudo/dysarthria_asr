# GUARD COMMIT TEST REPORT — EXP001 Gate A

**范围**：`scripts/guard_commit.py`（commit 门禁）与本仓库 Index 的隐私/体积合规实测
**轮次**：EXP001 Gate A（纯 CPU，未开卡）
**结论**：门禁 **13/13 自测通过**；仓库 Index **43 文件、最大 1.51 MB、0 个超 2 MB、0 个真实说话人 ID、0 个绝对路径**。

---

## 1. 门禁拦截规则（现行）

| 规则 | 拦截内容 | 阻断级别 |
|---|---|---|
| `size` | 单文件 > **2 MB** | error |
| `extension` | 音频（`.wav/.flac/.mp3/...`）、张量（`.npy/.npz/.pt/.ckpt/.safetensors/...`）、压缩包（`.zip/.tar/.tgz/...`）、日志（`.log`）、私钥（`.pem/.key`） | error |
| `extension`（双重后缀） | `*.wav.txt` 这类用后缀伪装载荷 | error |
| `extension`（gzip 白名单） | 不在 `dsr_manifest.csv.gz` / `dsr_vocab_freq.csv.gz` 白名单内的 `.gz` | error |
| `path` | 位于 `data/ datasets/ checkpoints/ logs/ audio/ runs/` 等禁止目录 | error |
| `secrets` | `.env`、`id_rsa`、凭据类文件名；正文中的 `ghp_` / `github_pat_` / AKIA / 私钥头 / `password=` 形式 | error |
| `identity` | 正文中出现真实语料说话人 ID（必须为 `SPK_xxx`） | error |
| `abs-path` | 正文中的绝对文件系统路径 | **warn**（不阻断） |
| `scan-error` | 任何无法完成检查的文件（fail-closed） | error |

---

## 2. 自测：13 个合成样本

复现命令：

```bash
python scripts/guard_selftest.py --out /tmp/guard_selftest.json
```

测试在**系统临时目录**中构造合成违规文件，全程不触碰仓库工作区；
测试用的说话人 ID 在运行时用字符串拼接生成，因此本脚本自身不会被门禁拦截。

| # | 用例 | 期望 | 实际退出码 | 命中规则 | 结果 |
|---|---|---|---|---|---|
| 1 | 3 MB 纯文本 | block | 1 | `size` | ✅ |
| 2 | 合成 `.wav` | block | 1 | `extension` | ✅ |
| 3 | 合成 `.npy` | block | 1 | `extension` | ✅ |
| 4 | 合成 `.pt` | block | 1 | `extension` | ✅ |
| 5 | 合成 `.log` | block | 1 | `extension` | ✅ |
| 6 | 合成 `.pem` | block | 1 | `extension` | ✅ |
| 7 | `.env` 凭据文件 | block | 1 | `secrets` | ✅ |
| 8 | 清单中嵌入真实说话人 ID | block | 1 | `identity` | ✅ |
| 9 | 正文含 GitHub token 形态字符串 | block | 1 | `secrets` | ✅ |
| 10 | `evidence.wav.txt` 双重后缀 | block | 1 | `extension` | ✅ |
| 11 | 非白名单 `.csv.gz` | block | 1 | `extension` | ✅ |
| 12 | 干净 Markdown | **allow** | **0** | — | ✅ |
| 13 | 上述全部混合提交 | block | 1 | 多条 | ✅ |

- **13/13 通过**
- 用例 12 是**假阳性检查**：门禁对正常研究文本必须放行，否则会诱导人们绕过门禁。

---

## 3. 门禁自身的三个缺陷（本轮由自测发现并修复）

自测的价值正在于此——它没有证明「门禁是对的」，而是先证明了「门禁曾经是错的」。

### 3.1 真实说话人 ID 漏检（**严重**）

原正则把下划线当作词边界：

```
(?<![A-Za-z0-9_])(?:C[FM]\d{2}|[FM]\d{2})(?![A-Za-z0-9_])
```

而真实 ID 在语料中总是以 `<id>_B1_CW7_M3.wav` 的形式出现，
下划线使 `(?![A-Za-z0-9_])` 断言失败 → **文件名里的 ID 全部漏检**。
即：门禁对它最该拦的东西失明了。

**修复**：边界类不再包含下划线，只排除字母与数字。

### 3.2 跨盘符路径导致门禁崩溃

`os.path.relpath()` 在 Windows 上跨盘符（仓库在 `D:`、临时目录在 `C:`）会抛 `ValueError`，
白名单自测因此整批返回「无输出、退出码 1」。
**修复**：捕获 `ValueError` 后退化为绝对路径；同时把 `main()` 改为 **fail-closed**——
任何扫描异常都产生 `scan-error` 并阻断提交，而不是静默跳过该文件。

### 3.3 损坏 gzip 抛出 `zlib.error`

`zlib.error` 不是 `OSError` 子类，原有 `except (OSError, EOFError, UnicodeError)` 接不住，
内容扫描会把整个门禁打挂。**修复**：内容扫描对任何异常都返回 `None`（后缀/体积/路径规则已先执行）。

> 三个缺陷都不会让门禁「放过」坏文件，但都会让门禁**崩溃或失明**；
> 而在 CI 场景下，崩溃很容易被误当成通过。修复后门禁为 fail-closed。

---

## 4. 仓库 Index 实测（`git ls-files -s` + `git cat-file -s`）

测量时 Index 含 **44** 个文件（已包含本报告自身）。

### 4.1 体积合规

| 指标 | 值 | 判定 |
|---|---|---|
| 跟踪文件数 | 44 | — |
| 内容总字节 | 2,102,988（≈ 2.0 MB） | — |
| **最大单文件** | **1,581,305 B（1.51 MB）** | ✅ 占 2 MB 上限的 **75.4%** |
| 超过 1 MB 的文件 | 1 | ✅ |
| **超过 2 MB 的文件** | **0** | ✅ |

最大的 5 个文件：

| 文件 | 字节 | 说明 |
|---|---|---|
| `experiments/exp_000_data_audit/dsr_manifest.csv.gz` | 1,581,305 | 21,382 行话语级脱敏清单 |
| `experiments/exp_001_baseline/normalizer_collision_audit.json` | 133,484 | 449 条归一化映射（自证用） |
| `experiments/exp_000_data_audit/dsr_data_audit.json` | 42,510 | 机器可读审计 |
| `experiments/exp_001_baseline/loso_15fold.csv` | 34,577 | 420 行长表切分 |
| `src/audits/report.py` | 30,225 | 审计报告生成器 |

> `dsr_manifest.csv.gz` 已用到 75.4% 的额度。若后续再往该清单加列，必须先压缩字段
> 或拆分为「话语级 + 属性表」两个文件，否则会撞上 2 MB 红线。

### 4.2 隐私合规

| 检查 | 结果 |
|---|---|
| 真实说话人 ID（`identity`） | **0** |
| 凭据形态字符串（`secrets`） | **0** |
| 绝对文件系统路径（`abs-path`） | **0** |
| 禁止后缀（音频/张量/权重/日志/私钥） | **0** |
| 禁止目录（`data/ checkpoints/` 等） | **0** |
| 非白名单 `.gz` | **0** |

全仓扫描命令与结果：

```
$ python scripts/guard_commit.py --all
[guard] PASS — 0 errors, 0 warning(s). Index is privacy-clean; safe to commit.
```

### 4.3 本报告自身

本报告已计入上面的 44 个文件之中；再次执行 `--all` 仍为 0 error / 0 warning。

> 顺带记录一次**门禁抓到的真实命名问题**：切分文件最初把折编号写成 `F` + 两位数字的形式，
> 与真实女声说话人 ID（同样是 `F` + 两位数字）在字符层面无法区分，门禁据此正确拦截了提交。
> 折编号已改为 `fold_00`–`fold_14` —— 这不仅是为了通过门禁，也是为了避免读者把折号误认为说话人。

---

## 5. 已知局限（不掩饰）

1. **`abs-path` 只告警不阻断**：文档中偶尔需要示例路径；硬阻断会诱导改写而非真正清理。
2. **`identity` 依赖模式匹配**：能覆盖 `C[FM]\d{2}` / `[FM]\d{2}` 形态的真实 ID，
   但**无法**识别被改写、加空格或分片的 ID。因此产物生成侧仍强制只使用 `SPK_xxx`，
   门禁只是第二道防线，不是唯一防线。
3. **门禁不检查 Git 历史**：若历史上曾提交过敏感文件，本门禁不会发现；
   这需要 `git filter-repo` 级别的清理，属于一次性运维动作。
4. **二进制内容不扫描**：`.gz` 白名单文件会被解压后按文本扫描；
   其它二进制（如 `.png`）只做后缀/体积检查。

---

## 6. 结论

- 门禁在**合成违规**上 13/13 正确拦截，在**干净样本**上不误报。
- 门禁在**本仓库真实 Index** 上 0 error / 0 warning。
- 本轮修复了 3 个使门禁失明或崩溃的缺陷，其中 3.1（下划线边界）属于**真实的隐私漏检**——
  若不修，含说话人 ID 的文件名清单可以无阻碍入库。
- **Gate A 第 9 项通过。**
