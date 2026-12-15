# v0.16 马克杯多方向抓取与防滑控制

每种策略在同样的 24 个场景各尝试一次。前 8 个复用 v0.15 留出场景，后 16 个是新场景。尺寸交替为 0.95 和 1.08 倍。只测试仿真中直立、单独摆放的马克杯。每次重置后使用相同的扰动种子。不同策略的时长包含失败后的撤回，提前中止会缩短平均时间。

## 自主选择

| 方案 | 放稳 / 24 | 后 16 场放稳 | 损伤 | 滑落 | 平均仿真秒 |
|---|---:|---:|---:|---:|---:|
| v0.13 已知类别几何 | 4 | 3 | 20 | 0 | 9.58 |
| v0.14 深度几何评分 | 3 | 1 | 21 | 0 | 9.38 |
| v0.14 学习姿态 | 4 | 3 | 15 | 5 | 9.56 |
| 新选点与轨迹，旧风险控制 | 3 | 1 | 21 | 0 | 9.76 |
| v0.16 自动选择 | 19 | 13 | 4 | 1 | 12.62 |

旧几何使用单物体窗口、已知类别和固定高度。两个 v0.14 方案使用原始分类权重与风险控制。v0.16 假设目标为马克杯，从深度图估算杯口中心、高度和把手方向。仿真真值仅用于场景、接触和传感器模拟及评估。新旧方案同时改变了候选姿态和轨迹，不能将全部差异归因于学习。

自动模式 23 次选择杯身，1 次选择杯沿，放稳数与固定杯身候选相同。当前更适合优先夹杯身。只夹把手仍不可靠，混合夹持损伤风险高。

## 指定部位

沿用 v0.15 标准，杯心高于 75 mm 且在抬升或搬运期间至少 3 个采样点的双指最强接触符合要求，最终还要通过原抓放判定。杯沿按局部高度至少 14 mm 乘尺寸系数判定。混合夹持要求一指接触把手，另一指接触杯身或杯沿。接触部位可随搬运改变。

| 指定部位 | 固定候选 | 旧控制 | 关闭增力 | 新控制 | 新控制损伤 | 新控制滑落 |
|---|---:|---:|---:|---:|---:|---:|
| 杯沿 | 10 | 14 | 11 | 13 | 4 | 5 |
| 只夹把手 | — | 0 | — | 0 | 0 | 24 |
| 把手与杯壁混合 | 2 | 6 | 5 | 6 | 17 | 1 |
| 杯身 | 19 | 2 | 19 | 19 | 4 | 1 |

前四列为 24 次中的严格成功数。固定候选按训练集平均得分选取，仍随深度定位。后三种控制使用同一学习姿态。关闭增力保留新力伺服，关闭基于延迟触觉的额外夹力。旧控制沿用风险修正与连续反馈 PPO。相同场景和动作在同一控制器下可复用结果。

杯沿开启增力后滑落从 9 次降至 5 次，损伤从 3 次升至 4 次。同姿态旧控制有 14 个严格成功、8 次损伤。小样本结果尚不足以说明新控制在所有部位都更优。

## 训练采样

| 部位 | 尝试 | 严格成功 | 损伤 | 滑落 |
|---|---:|---:|---:|---:|
| rim | 260 | 43 | 95 | 118 |
| handle | 40 | 0 | 1 | 39 |
| bridge | 120 | 13 | 87 | 20 |
| body | 40 | 26 | 10 | 4 |

## 逐场景记录

自动选择列为动作编号。各结果列记录放稳或失败原因，指定部位以严格成功为准。

| 种子 | 尺寸 | 旧几何 | 深度几何 | 学习姿态 | 自动选择 | 自动结果 | 杯沿 | 只夹把手 | 混合 |
|---|---|---|---|---|---|---|---|---|---|
| 970000 | 0.95 | damage | damage | damage | 14 | pass | damage | slip | pass |
| 970001 | 1.08 | damage | damage | damage | 14 | pass | pass | slip | damage |
| 970002 | 0.95 | damage | damage | damage | 14 | damage | slip | slip | damage |
| 970003 | 1.08 | damage | pass | slip | 14 | damage | damage | slip | damage |
| 970004 | 0.95 | damage | pass | damage | 14 | pass | slip | slip | damage |
| 970005 | 1.08 | damage | damage | damage | 14 | pass | placement | slip | damage |
| 970006 | 0.95 | damage | damage | damage | 14 | pass | pass | slip | pass |
| 970007 | 1.08 | pass | damage | pass | 14 | pass | pass | slip | damage |
| 1680000 | 0.95 | pass | damage | damage | 14 | pass | pass | slip | damage |
| 1680001 | 1.08 | damage | damage | damage | 14 | pass | slip | slip | damage |
| 1680002 | 0.95 | damage | damage | damage | 14 | pass | pass | slip | damage |
| 1680003 | 1.08 | pass | damage | damage | 14 | pass | damage | slip | damage |
| 1680004 | 0.95 | damage | damage | slip | 14 | damage | damage | slip | pass |
| 1680005 | 1.08 | damage | damage | damage | 14 | pass | slip | slip | damage |
| 1680006 | 0.95 | damage | pass | pass | 14 | slip | pass | slip | damage |
| 1680007 | 1.08 | damage | damage | damage | 2 | pass | pass | slip | damage |
| 1680008 | 0.95 | pass | damage | damage | 14 | pass | pass | slip | pass |
| 1680009 | 1.08 | damage | damage | pass | 14 | pass | pass | slip | damage |
| 1680010 | 0.95 | damage | damage | slip | 14 | pass | pass | slip | pass |
| 1680011 | 1.08 | damage | damage | slip | 14 | pass | pass | slip | damage |
| 1680012 | 0.95 | damage | damage | slip | 14 | damage | pass | slip | damage |
| 1680013 | 1.08 | damage | damage | damage | 14 | pass | placement | slip | slip |
| 1680014 | 0.95 | damage | damage | damage | 14 | pass | pass | slip | pass |
| 1680015 | 1.08 | damage | damage | pass | 14 | pass | slip | slip | damage |
