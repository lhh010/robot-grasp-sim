# R5 · 双轴错位下的四边重标定

[预注册协议](PROTOCOL.md) · [探针原始记录](probe.xz) · [开发冻结清单](frozen.json) · [开发结果](dev/summary.json) · [独立留出结果](holdout/summary.json) · [原始样本复验](regression/holdout/summary.json)

**每轴错位 8 mm 的新压力测试中，重判轻从 9/180 降到 0/180，轻物覆盖从 6/120 提到 80/120。** 使用独立探针定位扰动 ±0.2 mm。放宽到 ±0.5 mm 时二分标定全部弃权，固定扫描可覆盖 74/120。详见[同样本对照](#与主线固定扫描的同样本对照)。

## 原来的两次误判

[方形称重区实验](../scale_region/)中，标定中心沿 x 和 y 各偏 8 mm，旧的 3 mm 余量放过两件 155 g 方盒。局部秤只读到部分支撑力，压力流仍给出了稳定的低读数。四边重标定后，两件方盒在四个方向都弃权。下表中的漏载只用于事后解释。

| 原始记录 | 旧标定偏差 (x, y) | 漏载中位数 | 局部估重 | 首帧轮廓超出实际边缘 |
|---|---:|---:|---:|---|
| [52 mm 方盒，9460100](../scale_region/holdout/004.xz) | (+8, −8) mm | 77.50 g | 79.4 g | 右侧 1.14 mm，下侧 1.96 mm |
| [43 mm 方盒，9460107](../scale_region/holdout/072.xz) | (+8, +8) mm | 38.75 g | 114.5 g | 上侧 0.48 mm |

![旧 3 mm 余量只覆盖 4 件轻物且误判 2 件重物。四边重标定覆盖 44 件轻物，重判轻归零。](coverage.svg)

旧样本压力流的 8 mm 结果为轻覆盖 **4 → 44/60**，重判轻 **2 → 0/60**。恢复了 40 件，原有 4 件全部保留。按种子配对重采样，覆盖增量的 95% 区间为 [36, 44] 件，拦截误判为 [0, 5] 件。每轴偏 2 mm 时，覆盖 31 → 44/60，两种规则都没有重判轻。直接把旧余量扩大到 9 mm，在 8 mm 偏差下会让全部 120 件至少在一个方向弃权。

未覆盖的 16 件轻物中，13 件漏载超过 5 g，1 件读数不稳定。只有 2 件能在已知正确边界、仅保留 0.75 mm 轮廓余量时额外通过。最大的 52 mm 方盒仍是 0/12，其中 11 件有实际漏载。这里复用了已知失败样本，只作回归检查。

## 怎样重新找到称重区

1. **在物体上桌前测边。** 在独立场景中放置 100 g 球，按首帧深度反投影并拟合球心，从桌面连续 50 个求解步得到局部读数。旧标定只用于确定搜索窗口。每边先找一内一外两个端点，再二分六次，把指令位置间隔缩至 0.375 mm。
2. **检查四个角。** 逐角检查双轴均在内、仅 x 越界和仅 y 越界三种位置。每次标定共 44 个位置、通常 88 次读数。两次读数不一致时再读一次。无法形成多数、坐标无效或任一角不一致时，整次标定失效。
3. **只用可观测量判别。** 在每条边最后一个有载位置的实测坐标上向内留 0.35 mm，再要求物体首帧轮廓距四边至少 0.75 mm。只有通过检查才保留[原局部秤](../table_scale/)的结果。物体质量、坐标偏差标签、全桌参考与接触点都不进入筛选器。

9 个旧中心共用 348 个不同位置的球体仿真记录。每个种子和旧中心分别模拟定位误差与读数噪声。重复读数复用同一位置的稳态载荷，未模拟球体重新放置。单次读数反转增加一次复核。另一个故障让某个内角持续无载，整次标定应当失效。定位与轮廓误差预算仅适用于这里的相机、平整桌面及刚性单物体。旋转、接缝传力、多物体和标定后漂移未验证。

## 独立复验

开发种子 9471000–9471003，共 60 次。固定 0.95 N 抓放全部严格成功。8 mm 压力流下，135 g 和 140 g 分别识别 8/12 和 5/12，重判轻 0/36。开发通过后在 `d61c839` 冻结标定、评分代码和开发数据。留出组有 12 个新种子、5 种几何，每组分别执行 135、140、145、150 和 155 g 五个初态。

轻物指 135 和 140 g，重物包括 145 g。非零偏差取四个符号组合。每个初态只计一次，轻物须四向均判轻，重物任一方向判轻就计误判。任一方向无判定即计弃权，可与误判重叠。漏载判轻指漏载中位数大于 5 g 且任一方向判轻，包含轻物与重物。

### 300 次新执行

固定档 **300/300 严格成功并释放**，无碰撞、高载、报警或拒绝。刚性仿真没有独立损伤模型。60 组同种子、同几何的五档质量中，13 组首帧深度不完全相同，13 组路径摘要不完全相同。各筛选器按同一质量的同一次执行配对，未把跨质量样本当作相同轨迹。

| 压力流 | 每轴偏差 | 135 g /60 | 140 g /60 | 重判轻 /180 | 弃权 /300 | 漏载判轻 |
|---|---:|---:|---:|---:|---:|---:|
| 仅局部称重 | — | 58 | 47 | 30 | 10 | 50 |
| 旧 3 mm | 0 mm | 42 | 32 | 0 | 90 | 0 |
| 四边二分 | 0 mm | 45 | 35 | 0 | 75 | 0 |
| 旧 3 mm | 2 mm | 32 | 25 | 0 | 140 | 0 |
| 四边二分 | 2 mm | 44 | 34 | 0 | 80 | 0 |
| 旧 3 mm | 8 mm | 3 | 3 | 9 | 285 | 15 |
| 旧 9 mm | 8 mm | 0 | 0 | 0 | 300 | 0 |
| **四边二分** | **8 mm** | **45** | **35** | **0** | **75** | **0** |
| 正确坐标与 0.75 mm 余量，仅参考 | — | 47 | 36 | 0 | 65 | 0 |

8 mm 压力流下，四边二分比旧 3 mm 规则多识别 **74 件轻物**，原来的 6 件都保留。145、150、155 g 各拦截 3 次误判，集中在 3 个种子。按种子整块重采样 10000 次，覆盖增量的 95% 区间为 [69, 79] 件，拦截误判为 [0, 18] 件。后一个区间包含零，样本内清零不足以保证其他场景也没有误判。常规流下轻覆盖 8 → 94/120，重判轻 9 → 0/180。

| 8 mm 压力流 | 135 g /12 | 140 g /12 | 旧重判轻 /36 | 新重判轻 /36 |
|---|---:|---:|---:|---:|
| 方盒 34×40 mm | 11 | 7 | 0 | 0 |
| 方盒 43×50 mm | 8 | 4 | 3 | 0 |
| 方盒 52×58 mm | 3 | 3 | 6 | 0 |
| 圆柱 40×47 mm | 11 | 10 | 0 | 0 |
| 圆柱 49×56 mm | 12 | 11 | 0 | 0 |

按漏载、称重和轮廓依次归因，未覆盖的 40 件轻物中，20 件漏载超过 5 g，4 件有效样本不足，11 件 140 g 物品的局部估重未通过判轻门槛，2 件即使坐标正确也无法通过轮廓检查，另 3 件被标定余量挡住。继续缩小标定余量的收益有限。优先验证部分承托的独立检测，以及感应区转动时角点能否检出失配。

### 与主线固定扫描的同样本对照

主线 [alpha.79](../square_calibration/) 在开发冻结后发布。按[补充对照说明](COMPARISON.md)重放，每轴 8 mm、压力流，表中是正确判轻数。前两列历史组只有 135 g 轻物。末列新组同时含 135 和 140 g。三组均未出现重判轻或漏载判轻。[完整统计](comparison.json)列出各质量和失败次数。

| 探测方式 | 位置扰动 | 轮廓余量 | PR #1 /60 | alpha.79 确认 /60 | 本次新组 /120 |
|---|---:|---:|---:|---:|---:|
| 固定扫描，原规则 | ±0.5 mm | 3 mm | 31 | 33 | 59 |
| 固定扫描 | ±0.5 mm | 0.75 mm | 43 | 43 | 74 |
| 固定扫描 | ±0.2 mm | 3 mm | 31 | 33 | 60 |
| 固定扫描 | ±0.2 mm | 0.75 mm | 42 | 43 | 74 |
| 四边二分 | ±0.2 mm | 3 mm | 35 | 38 | 67 |
| **四边二分** | **±0.2 mm** | **0.75 mm** | **44** | **45** | **80** |
| 四边二分，超出位置预算 | ±0.5 mm | 0.75 mm | 0 | 0 | 0 |

在同为 ±0.2 mm 的条件下，把固定扫描的余量从 3 mm 改为 0.75 mm，新组多识别 14 件。保持 0.75 mm 再改为四边二分，多识别 6 件。固定扫描每方向用 56 个位置各读一次。二分用 44 个位置、88 读，单次载荷反转需 89 读。主试验新留出共 108 次标定（含 0、2、8 mm），单次反转均恢复原结果，角点故障均拒绝。

**位置预算决定适用范围。** 8 mm 描述旧称重区标定中心的错位，±0.2 或 ±0.5 mm 描述独立探针的位置扰动。后者放大到 ±0.5 mm 时，二分方案在每组的 48 次标定中全部弃权。此时可事先选用通过角点检查的固定扫描与 0.75 mm 轮廓余量。标定失败一律弃权，不在失败后切换传感假设。结果只支持离线筛选，未改变默认夹力或开启自动降档。

### 在代码中使用

`read(x_mm, y_mm)` 返回相机相对坐标下的实测 x、y 毫米值和局部克数。标定发生在目标放置之前，目标仅需首帧深度和局部秤的布尔判断。以下两种标定按事先选定的探测方式使用。

```python
from robot_grasp.so101 import region_calibration, region_guard, square_calibration

# 二分探测
region = region_calibration.calibrate(old_center_mm, read)
vote = region_guard.decide(depth, local_light, region)

# 使用 alpha.79 固定扫描时，转换其四个有向距离
limits = square_calibration.calibrate(probe_xy, probe_loads, old_center_mm)
fixed_vote = region_guard.decide(depth, local_light, region_guard.fixed_rectangle(limits))
```

两个入口都保留 `True`（轻）、`False`（未判轻）和 `None`（弃权）。不会向执行器发指令。
## 归档与复现

在项目根目录激活虚拟环境。原始环境为 Linux x86_64、Python 3.12.3、MuJoCo 4.1.0、NumPy 2.5.5。以下只需重放，图由原样本的逐例结果重建。最后一行按仓库原始字节校验。

```sh
python -m unittest -v tests.test_region_calibration tests.test_region_probe tests.test_region_trials tests.test_region_guard tests.test_scale_region tests.test_scale_region_sensor tests.test_table_scale tests.test_load_confirmation tests.test_scale_boundary tests.test_edge_calibration tests.test_adaptive_probe tests.test_online_relief tests.test_square_calibration tests.test_threshold_relief
python -m robot_grasp.so101.region_trials verify
python -m robot_grasp.so101.region_trials verify --split holdout
python -m robot_grasp.so101.region_trials verify --historical
python -m robot_grasp.so101.region_trials verify --historical --split holdout
python -m experiments.region_calibration.plot
python -m experiments.region_calibration.compare --verify
sha256sum -c experiments/region_calibration/archive.sha256
```

重新采集使用尚不存在的目录。Linux 无窗口环境设置 `MUJOCO_GL=egl`、`OPENBLAS_NUM_THREADS=1`、`LP_NUM_THREADS=1`。跨平台重跑物理轨迹可能存在浮点差异。

```sh
python -m robot_grasp.so101.region_trials prepare --root __pycache__/four_edges
python -m robot_grasp.so101.region_trials collect --root __pycache__/four_edges
python -m robot_grasp.so101.region_trials collect --root __pycache__/four_edges --split holdout
python -m robot_grasp.so101.region_trials regression --root __pycache__/four_edges
python -m robot_grasp.so101.region_trials regression --root __pycache__/four_edges --split holdout
```

`probe.xz` 和编号文件均为 XZ 压缩的 JSON。每个探针位置保存指令、深度和 50 步接触。每个新编号文件含同种子同几何的五条质量记录，编号为首条记录从零开始的索引，字段与[原实验](../scale_region/#归档与复现)一致。每个 `summary.json` 的 `scans` 按种子和旧中心给出区域、读数次数及故障复核结果。`cases.json.xz` 逐例保留轮廓、称重、漏载和各方法的判定。非零偏差的方向顺序为 (−,−)、(−,+)、(+,−)、(+,+)。

### 复核记录

在同一环境中重放新、旧四组归档及 alpha.79 对照，全部逐项一致。另用独立脚本从轮廓、秤估计和区域坐标核对 24,192 项逐方向判定。归档后另行重跑留出组索引 87、238、259、296 的物理执行，四条记录均与原始归档相同，未将复跑计入样本数。

67 项相关测试通过。分批执行 `python -m unittest -v`，按发现的测试名核对，共 875 项，858 通过、14 项因稀疏检出不含可选历史记录而跳过、3 项未通过。本次新增 19 项均通过。以下三项在同一虚拟环境的主线 `82bb19b` 上都复现，原断言、归档与权重保持不变。

- 加速度预检的 `energy[0]` 为 0.014379706162178232，原归档为 0.014379706162178235。
- 双确认开发归档的逐例浮点数有 216 处差异，最大绝对差约 8.35×10⁻¹⁴，汇总一致。
- 杯把策略重拟合的权重最大绝对差为 0.00239666。

```sh
python -m unittest -v tests.test_acceleration_contrast.AccelerationContrastTests.test_archived_preflight tests.test_dual_confirmation.DualConfirmationTests.test_archive tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs
```
