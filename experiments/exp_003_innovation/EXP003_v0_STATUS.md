# EXP003 v0.x 归档状态登记

- `v0.3.2`（D1 七臂 × 2 折 = 14 单元设计，运行于 Kaggle T4 fp16）归档状态：

  **`EARLY_STOPPED / INCOMPLETE 12 OF 14 / EXPLORATORY`**

- 已完成 12/14 单元（R1 6 + R2 6）：`fold_05` 的 V0/V1/V2/V3/V4/V6（缺 V5，10.5 h 软停于 eval 14 / step 5110 后可续跑，但不再续跑）；`fold_08` 的 V0/V1/V2/V3/V4/V6（V5 于单元结束做路由统计时触发 `RouterCollapseError`，exit 7，未入 done 台账）。
- 旧版所有规格（`EXP003_SPEC_v0.1–v0.3.2.md`）、代码（`exp003_adapters.py`、`engine.py`、`run_exp003_d1.py`）、测试（旧 106 项）与探索性结果原样保留，**不修改、不删除**。
- 该 12/14 结果仅作**探索性**记录：不得用于检验假设 H1–H3、不得进入正式统计家族；v2.0 起以 M1–M4（V1 参考）重新设计与授权（见 `EXP003_SPEC_v2.0.md`）。
