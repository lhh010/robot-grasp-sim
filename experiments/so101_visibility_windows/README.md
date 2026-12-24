# v0.72 · 重叠局部窗口未通过独立验证

[预注册协议](PROTOCOL.md) · [开发集汇总](dev_summary.json) · [留出集汇总](holdout_summary.json)

**结论：不采用 50% 局部阈值。** 原 v0.71 的全局 2% 共同缺测门槛保持不动。这里仅在其仍判空时增加一个局部拒绝条件，不执行路线、不改默认控制。局部窗口能减少稀释，但角落缺测也可能集中在同一窗口。

## 实验结果

20 个开发初态（4 种子 × 5 布局）。0.15–0.50 均通过开发准入，按冻结协议取最大 0.50；老门槛余下 3 次误空全部拒绝，无正常/角落对照新增拒绝。0.60 仍漏 1 次。此后冻结 0.50，不再选择阈值。

60 个独立留出初态（12 种子 × 5 布局，其中 48 有盒），下表是同场景配对模式输出，不是独立样本数。每种模式共有 48 有盒、12 无盒；误空仅以有盒为分母，误拒以无盒为分母。

| 模式 | 无门槛误空 | 原全局 2% 后误空 | 加局部 50% 后误空 | 无盒拒绝：原→新 |
|---|---:|---:|---:|---:|
| clean | 0 | 0 | 0 | 0→0 |
| 44 both（正对照） | 38 | 0 | 0 | 12→12 |
| 60 both（正对照） | 48 | 0 | 0 | 12→12 |
| 44 corner | 0 | 0 | 0 | 0→0 |
| 60 corner | 0 | 0 | 0 | 0→2 |
| 28 both | 0 | 0 | 0 | 0→0 |
| 32 both | 2 | 2 | **1** | 0→0 |
| 36 both | 12 | 10 | 0 | 1→10 |
| 44 shift8 | 17 | 0 | 0 | 12→12 |
| 44 shift12 | 0 | 0 | 0 | 1→9 |

五种新模式合计 31 个误空输出→12→1；额外挡住 11/12，但仍有 1 个误空，且无盒目标缺测拒绝增加 17 次（14→31）。28、偏移 12 未产生原始误空，偏移 8 已全被全局条件挡住，均不证明局部规则有效。两种原正对照全局规则已经足够挡住本批误空。

新漏判出现在右侧近方盒 seed 5840111、32 px：全局 1.4763%，最大局部 49.8696%（1147/2300）。两次新无盒角落误拒是 seed 5840106、5840107 的 60 px 对照，局部 68.251%（718/1052）及 87.755%（731/833），共同缺测窗口均在相对杯中心 (-60,+60) mm。单看分数无法同时消除本批上述错误：拒绝漏判需阈值低于 49.8696%，保留两个角落对照需至少 87.755%。这只是冻结留出后的误差归因，不重新选阈值。

144 个有盒的 clean/44 corner/60 corner 拟合保持不变（真实盒相对加边框最大突出为 0 mm）。新目标缺测模式没有输出拟合盒，故新增欠拟合为零但此类危险未被验证。36 个无盒正常/角落对照中 34 个仍判空、2 个被新规则拒绝。全 80 初态、800 个回放模式、1600 个视角记录均通过原始输入/状态摘要、全局整数计数一致性、掩码面积及整图缺测 ≤4% 检查；0 arm step、0 缺杯、0 不支持窗口。并非 1600 个独立采集帧。

## 复现

仓库根目录，MuJoCo 4.1.0 / Python 3.12.16 / NumPy 2.5.5，Linux EGL；Windows 用项目 venv。输出目录应独立于归档。

```sh
python -m unittest -v tests.test_visibility_windows tests.test_visibility_spatial tests.test_empty_visibility tests.test_local_depth_holes
python -m robot_grasp.so101.visibility_windows dev --out scratch/v072-dev
python -m robot_grasp.so101.visibility_windows holdout --dev-summary scratch/v072-dev/summary.json --out scratch/v072-holdout
python -m robot_grasp.so101.visibility_windows dev --read experiments/so101_visibility_windows/dev_rows.json.gz --out scratch/v072-dev-review
python -m robot_grasp.so101.visibility_windows holdout --dev-summary experiments/so101_visibility_windows/dev_summary.json --read experiments/so101_visibility_windows/holdout_rows.json.gz --out scratch/v072-holdout-review
python -m unittest -v
```

两份压缩逐场景档案重算汇总均逐字节一致。当前验证仅针对 NaN 缺测；有限填补值、过期像素或有效但错误的原始深度不等于可靠可见。暂停继续在此留出集上调窗口/阈值，不接入路线权限。下一步先检查深度原始有效性来源（原始洞、有限背景填补、同样填补但保留原始掩码），再推进触觉反馈退化和 R5 未知物品/跨臂接口，避免把缺测守门专项误当成抓取成功率。真实相机、机器人和新物品泛化均未验证。

## 回归检查

定向 20/20。全量 279/280（321.551s），唯一失败是 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`；同环境未修改的 main 用单独测试复现相同 55/120 差异，最大绝对差 0.00401751，不是本次新增回归。保留[全量日志](unittest_full.txt)及[原主线复现日志](unittest_pristine.txt)。
