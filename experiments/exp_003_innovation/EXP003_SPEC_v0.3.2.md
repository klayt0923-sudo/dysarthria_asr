# EXP003_SPEC v0.3.2 — 2 账号 × T4×2（4 卡）`fp16` 并行 + 11h 软停机 + 4 分片合并

| 字段 | 值 |
|---|---|
| 实验编号 | `EXP003` |
| 版本 | **v0.3.2（取代 v0.3.1；v0.1 / v0.2 / v0.3 / v0.3.1 文件保留不覆盖）** |
| 状态 | 工程适配完成（纯 CPU 验证）；**模型架构与 V0–V6 消融定义零改动** |
| 基座 | `openai/whisper-small.en`，冻结（241,734,144 参数） |
| 冻结配置 | `experiments/exp_003_innovation/exp003_config.yaml`（不变，SHA256 仍为 `8e62…bc6`） |
| 入口 | `src/train/run_exp003_d1.py`（v0.3.2） |

## 1. 迁移：2 个 Kaggle 账号 × T4×2（共 4 张 T4），统一 `fp16`

- lab-3090 的旧 `bf16` D1 进程已终止/无残留，产物不参与合并；**全部 14 个 D1 单元统一在
  4 张 T4 上用 `fp16` 重跑干净**，绝不混拼 3090 bf16 与 T4 fp16。
- 两个账号凭证隔离：`~/.kaggle_acct1/kaggle.json` 与 `~/.kaggle_acct2/kaggle.json`（仓库外，
  `chmod 600`，严禁入 Git）；CLI 调用通过 `KAGGLE_CONFIG_DIR` 切换账号（并令
  `KAGGLE_API_TOKEN=<acct_dir>/access_token`，因 kaggle 2.2.6 的 token 读取路径只认
  `KAGGLE_API_TOKEN` 或 `~/.kaggle/access_token`）。`acct1 = ftea345`，`acct2 = uusbadfoas`。
- **4 分片（每账号 2 张 T4 并行，各自独立 `--out-dir`）**：

| 账号 | GPU | 分片 | 命令（fold / variants） |
|---|---|---|---|
| acct1 | 0 | `f05_s0` | `--folds fold_05 --variants V0,V1,V2,V6` |
| acct1 | 1 | `f05_s1` | `--folds fold_05 --variants V3,V4,V5` |
| acct2 | 0 | `f08_s0` | `--folds fold_08 --variants V0,V1,V2,V6` |
| acct2 | 1 | `f08_s1` | `--folds fold_08 --variants V3,V4,V5` |

- 正式 4 卡全开前，须先在 acct1 单跑一轮约 10 分钟的 T4 `fp16` Smoke（`--mode smoke` 入口保留），
  确认真机零 NaN 与显存正常。

## 2. 精度与断点（`--precision {bf16,fp16,fp32}`）

- `--precision` 默认 `bf16`（保持旧行为）；T4 上用 `fp16`：
  - 训练 step 严格按 `scaler.scale(loss).backward()` → `scaler.unscale_(optimizer)` →
    `clip_grad_norm_(1.0)` → `scaler.step(optimizer)` → `scaler.update()`
    （`src/train/engine.py` 增加了 scaler 存在时的 `scaler.step/update` 分支）。
  - **`ckpt.pt` 保存并恢复 `scaler.state_dict()`**（`Engine.save/load` 启用 scaler 字段）。
  - 验证（`evaluate_validation` / `_chunk_loss`）与 `generate_hypotheses` **保持 fp32**。
  - `fp32` 模式 = 无 autocast 无 scaler；`bf16` = autocast(cuda, bfloat16)。
- 报告记录 `precision.requested` / `precision.effective`（CPU 回退记为 `fp32(cpu_fallback)`）、
  `hardware`（device、device_name、torch、cuda_version）与 `git_commit`。
- 混拼防护：`unit_identity` 与 `stage_identity.json` 含 `precision`，同一 `--out-dir` 混用
  精度会在启动时 `IdentityMismatch`（退出码 4）。

## 3. 11h 软停机（`--max-session-seconds`，默认 39600）

- 每次 **0.5-epoch `ckpt.pt` 落盘之后**（`Engine.save` 先于 `eval_hook` 原子写）与**单元结束时**检查
  会话耗时；到点抛 `SoftStopRequested`：`status="PARTIAL_SESSION_STOP"`（不写 failure 报告），
  原子落盘 `ckpt.pt` / `d1_budget.json` / `d1_done.json`，**退出码 0**。
- 防 Kaggle 12h 强杀丢断点；下一轮同一 `--out-dir` 自动跳过已完成单元并从最新 `ckpt.pt` 续跑。

## 4. 分片隔离 + 预算 + 保留 `best.pt` + 合并校验

- CLI：`--folds fold_05|fold_08`（`fold_05, fold_08` 的非空子集）与
  `--variants V0,V1,V2,V6`（逗号分隔，`V0–V6` 的非空子集），各分片独立 `--out-dir`（防并发写坏账本）。
- 预算：**单分片硬上限 144,000 s（40 T4 GPU·h）**（`--budget-seconds` 超过即 `BudgetExceeded`，
  退出码 3）；**4 分片汇总硬上限 504,000 s（140 T4 GPU·h）**（由合并脚本校验）。
  旧的 lab 3090 总预算常量 `D1_BUDGET_SECONDS=162,000 s` 保留但不再作为默认分片预算。
- 保留 `best.pt`：`best_pt_policy="retain_all"`，D1 结束后**保留全部 14 个 `best.pt` 不删**；
  合并/报告仅引用 `best_step` 与 `best_sha256`。
- `scripts/merge_d1_shards.py`（纯 CPU）**强校验 4 分片**：
  - 并集必须恰好覆盖 14 单元（0 缺失、0 重复、0 额外）；
  - 所有分片 `git_commit` 相同、`precision.requested == fp16`；
  - 汇总真实总耗时（`elapsed_seconds_total` = 各 run 的 `elapsed_s` 之和）与预算
    （`used_seconds` 合计 ≤ 504,000 s；任一分片预算 ≤ 144,000 s）；
  - 输出 `status` ∈ {PASS, INCOMPLETE, INVALID} 与 `errors` 列表；CLI 退出码 0 仅当 PASS。

## 5. 私有数据集 `dsr-uaspeech-m5-private`

- `scripts/kaggle/package_dataset.py` fail-closed 打包：
  - `uaspeech_m5.tar.bin`：未压缩 tar，**严格 21,381 条** M5 音频（每条 manifest 的 `sha256_ref`
    与音频 sha256 逐一相等；缺失/多余/重复一律报错）；用 `.tar.bin` 后缀避免 Kaggle 自动解包。
  - `whisper_small_en.tar.bin`：冻结的 `whisper-small.en`（11 个文件）。
  - `bundle_manifest.json`：仅文件数与两份 `.tar.bin` 的 SHA256（无患者文本、无私钥）。
  - `dataset-metadata.json`（id `<user>/dsr-uaspeech-m5-private`）与 `anon_salt.txt`（私有，
    供 T4 上同一套 SPK 匿名映射）。
- 上传：`acct1` 用 `scripts/kaggle/upload_private_dataset.sh <staging> ~/.kaggle_acct1`
  （仅 `kaggle datasets create -p`，**不带 `-u/--public`**，默认 Private）；确认 `status == ready`
  且私有；若 `acct2` 未获 Collaborator 共享，则用同一 staging（把 `dataset-metadata.json`
  的 id 改为 `<acct2_user>/dsr-uaspeech-m5-private`）在 `acct2` 下上传一份同构私有数据集。

## 6. 双账号 Kaggle CLI 编排脚手架（`scripts/kaggle/`，无密钥、无音频路径硬编码）

- `kaggle_d1_runner.py`：在 Kaggle kernel 中运行（`--fold fold_05` 给 acct1 kernel、`--fold fold_08`
  给 acct2 kernel）：
  1. 定位 `/kaggle/input` 下 `bundle_manifest.json` + 两份 `.tar.bin`，校验 SHA256，解压到
     `/kaggle/tmp`（`audio`、`whisper-small.en`），幂等（marker 记录 sha256）；设 `DSR_ANON_SALT_FILE`；
  2. 可选从上一轮私有 checkpoints 数据集恢复（`--checkpoint-input` 或自动发现分片目录）；
  3. 两个分片子进程分别用 `CUDA_VISIBLE_DEVICES=0` 与 `CUDA_VISIBLE_DEVICES=1` 并行：
     `--folds <fold> --variants <V0,V1,V2,V6 | V3,V4,V5> --precision fp16`、
     `--max-session-seconds 39600`、`--budget-seconds 144000`、各自 `--out-dir`；
  4. 汇总退出码并在全部分片 exit 0 时调用 `scripts/merge_d1_shards.py`。
- `kernel-metadata.acct1.template.json` / `kernel-metadata.acct2.template.json`：均
  `is_private: true`、`enable_gpu: true`、`enable_internet: true`（占位符 `<KAGGLE_USER_ACCT1/2>`）。
- `upload_private_dataset.sh`：支持第二个参数 `acct_config_dir`，通过 `KAGGLE_CONFIG_DIR` 切换账号；
  绝不传 `-u/--public`；token 只从环境变量或账号目录读取。

## 7. 验证（CPU，全量 pytest）

- 新增/更新：`V0–V6` fp16（模拟）step-0 `max|Δlogit| == 0.0`、fp16 训练 + `GradScaler` 状态经
  `ckpt.pt` 恢复一致、11h 软停机退出码 0、`--folds/--variants` 4 分片独立 out-dir、
  `merge_d1_shards.py` 强校验（14/14、0 缺失 0 重复、同 commit/fp16、汇总预算≤504,000 s、
  重复分片判 INVALID）、预算上限 144,000 s、精度混拼拒绝、`best.pt` 保留、Kaggle 脚手架
  （两份私有模板、runner 命令、tar.bin 校验/解压与篡改报错）。
- 全量 `pytest` 与 `guard_commit.py` 通过后提交；**zero diff** 于 `src/models/exp003_adapters.py`。
- 本轮全程 `CUDA_VISIBLE_DEVICES=""`。
