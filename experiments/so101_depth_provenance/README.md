# v0.73 · 深度填补与原始测量来源

[冻结协议](PROTOCOL.md) · [开发集](dev_summary.json) · [留出集](holdout_summary.json)

**有限值不等于实测深度。** MuJoCo 停臂场景中，把局部缺测填为同一像素射线在桌平面的有限背景点，会把共缺测分数清零，导致原 2% 空场守门失效。保留原始有效性掩码可在相同填补图像、相同检测结果下恢复原始共缺测判断。这是一组感知回放诊断，不是硬件测试、完整路线许可或抓取成功率。

## 配对结果

20 个新开发初态（4 种子 × 5 布局），两种目标孔洞共 28 次有限填补后误空，保留原掩码后 0 次；8 个真实无盒目标孔洞被拒绝，正常和远角控制不变。按协议进入 60 个新独立留出初态（12 种子 × 5 布局），没有选取新阈值。每种模式有 48 个有盒、12 个无盒初态。下表的原始、有限填补、同填补加原掩码均使用冻结的全局 2% 阈值。

| 模式 | 原始孔洞误空 | 仅凭有限值误空 | 保留原掩码误空 | 无盒拒绝（有限→原掩码） |
|---|---:|---:|---:|---:|
| clean | 0 | 0 | 0 | 0→0 |
| 44 both | 0 | 37 | 0 | 0→12 |
| 60 both | 0 | 48 | 0 | 0→12 |
| 44 corner | 0 | 0 | 0 | 0→0 |
| 60 corner | 0 | 0 | 0 | 0→0 |

目标洞的 85 个误空输出（37/48、48/48）全部由原始有效性恢复阻止；它们是 48 个有盒场景的不同模式配对，不是 85 个独立场景，也不是新抓取执行。44 px 左/右近方盒均 12/12，左/右宽盒分别 5/12、8/12；60 px 四种盒布局均 12/12。实际真空场的 24 个目标洞模式输出也被拒，说明该门槛不能确认障碍存在；36 个无盒正常/远角控制全部保持空场。144 个有盒正常/远角拟合完全一致，最大真实突出为 0 mm；目标孔洞无拟合盒，故欠拟合未被实际验证。

44 px 目标模式共缺测分数 2.658%–3.209%，60 px 5.079%–6.095%，有限填补后两个分数均为 0；原掩码恢复所有全局整数计数与分数。远角模式有 33 次共同缺测减少（14/60 和 19/60），无决策变化。所有模拟填补像素均有正深度射线，未改原始渲染输入、状态或臂命令。整个开发与留出共 80 初态、400 个掩码模式、800 个视角记录、1200 个判定（模式 × 三种对照），不是独立采集帧。每个模式的无来源输入均返回 unknown_provenance，未验证实际相机能提供可信同帧掩码。

## 复现与边界

从最新 main e7f1a4a 起步，未覆盖维护者修复。Python 3.12.16 / MuJoCo 4.1.0 / NumPy 2.5.5，Linux EGL；Windows 使用项目 venv。输出独立目录。

```sh
python -m unittest -v tests.test_depth_provenance tests.test_local_depth_holes tests.test_empty_visibility tests.test_visibility_spatial tests.test_visibility_windows
python -m robot_grasp.so101.depth_provenance dev --out scratch/v073-dev
python -m robot_grasp.so101.depth_provenance holdout --dev-summary scratch/v073-dev/summary.json --out scratch/v073-holdout
python -m robot_grasp.so101.depth_provenance dev --read experiments/so101_depth_provenance/dev_rows.json.gz --out scratch/v073-dev-review
python -m robot_grasp.so101.depth_provenance holdout --dev-summary experiments/so101_depth_provenance/dev_summary.json --read experiments/so101_depth_provenance/holdout_rows.json.gz --out scratch/v073-holdout-review
python -m unittest -v
```

两份压缩逐场景结果重算汇总逐字节一致。零码转无效和保留原始掩码是未来设备输入契约，不是已连接的 SDK。真实传感器的其他错误（有效但不准的测量、帧间填补原因、遮挡、标定和同步）仍需专门验证。v0.71/72 已证实同一 2% 门槛对小孔仍有漏判，因此本结果不授权自动运动，默认检测与策略不变。暂停局部阈值扩展。下一步优先触觉采样延迟/丢包影子复核，区分接触载荷与仅有关节/夹爪位置的可观测性；保留 v0.20 对照后再进一步研究 R5 未知物品和迁移。

## 回归检查

定向 28/28。全量 302/303（338.451s），唯一失败仍为 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，在同环境、未修改的 e7f1a4a main 上单独复现 55/120 不一致、最大绝对差 0.00401751。不是本次变更引入，不放宽容差。详见[全量日志](unittest_full.txt)和[原主线复现](unittest_pristine.txt)。维护者之前记录的 Windows 291/291 全量是 v0.66–71 合并后，37/37 为 v0.72 定向，不能视为本轮 Windows 验证。
