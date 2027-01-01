# R5 · ±0.5 mm 探针扰动下的四边二分标定

[预注册协议](PROTOCOL.md) · [原 300 条记录复验](history/summary.json) · [开发集](dev/summary.json) · [冻结清单](frozen.json) · [新留出集](holdout/summary.json) · [归档校验](archive.sha256)

**初始中心每轴错位 8 mm，探针定位再受每轴 ±0.5 mm 扰动时，48 次标定全部通过。** 在 240 次新执行的压力流中，重判轻 0/120，轻物覆盖 73/120。与同样本固定扫描相比，新增 7 件、损失 0 件。保留原有 0.75 mm 轮廓余量和局部秤判定，未开启自动降力。

## 为什么旧方法全部弃权

[上次实验](../region_calibration/)假设探针定位扰动不超过 0.2 mm，再给球心拟合留 0.15 mm。44 个位置中只要任一轴的观测偏差超过 0.35 mm，整次标定就失败。定位扰动增至 ±0.5 mm 后，上次的 48 次 8 mm 标定均被拒绝。这里的 8 mm 是旧坐标的偏差，0.5 mm 是标定探针本身的定位扰动。

[新实现](../../robot_grasp/so101/probe_intervals.py)仍在每条边上检查两个端点并二分六轮，每个角核对内内、外内、内外三个位置。常规 44 个位置、88 读，单次载荷反转需要 89 读。重复读数只用于载荷表决，不能消除同一位置的坐标偏差。

- 对一条边，将该轴坐标换成朝外为正的方向。每个已确认有载的实测点减去 0.65 mm（0.5 mm 定位加 0.15 mm 拟合），给出这条边的保守下界。取所有下界中的最大值。轴向较早的有载点和两侧有载角点都能提供约束。
- 无载点只约束从有载位置向外跨过的那条边，给出的上界仅用于检查矛盾。最后内外点的指令间隔为 0.375 mm，带噪坐标可能逆序。只要误差区间相容，逆序本身不触发弃权。
- 定位超出预算、读数缺失或不可信、载荷无法表决、端点或角点不一致、边界矛盾时整次弃权。适用于轴对齐、静止、单物体和连通矩形区域。合成旋转与共同偏差测试仅复核拒绝逻辑，不保证检出所有旋转、接缝或多物体干扰。

## 新留出结果

在开发 48 次全部严格成功后，于 `a8de527` 冻结代码与开发记录。留出采用 12 个新种子、5 种几何、135/140/145/155 g 四档质量。固定 0.95 N，240/240 严格成功并释放，零碰撞、高载、报警和拒绝。刚性仿真未单独建模损伤。每个初态只执行一次，所有方法共享该初态的局部称重和首帧深度。

非零初始偏差取 x、y 的四个符号组合。轻物须四向均判轻，重物（含 145 g）任一方向判轻即计误判，任一方向无判定即计弃权。每个初态只计一次。下表均为每轴 8 mm 的压力流。固定扫描使用 alpha.79 的位置估计和 0.75 mm 轮廓余量，单点二分只采用各轴最后的有载点。

| 方法 | 标定失败 /48 | 135 g 判轻 /60 | 140 g 判轻 /60 | 总轻覆盖 /120 | 重判轻 /120 | 弃权 /240 |
|---|---:|---:|---:|---:|---:|---:|
| 旧二分，0.35 mm | 48 | 0 | 0 | 0 | 0 | 240 |
| 固定扫描 | 0 | 38 | 28 | 66 | 0 | 88 |
| 单点二分，0.65 mm | 0 | 41 | 30 | 71 | 0 | 76 |
| **多点二分，0.65 mm** | **0** | **42** | **31** | **73** | **0** | **72** |
| 已知正确边界，仅作参考 | — | 44 | 32 | 76 | 0 | 64 |

多点二分相对固定扫描的覆盖增量为 7 件，按种子整块配对重采样 10000 次的 95% 百分位区间为 [2, 13]。相对单点二分多 2 件，区间为 [0, 6]。这两件来自同一种子，不能据此断言在其他场景稳定优于单点。常规流下三种可用方法分别覆盖 78、84、86 件，均无重判轻。固定扫描每次用 56 个位置各读一次，二分减少放置位置但增加称重读数。

| 8 mm 压力流 | 固定扫描 /24 | 单点二分 /24 | 多点二分 /24 | 多点重判轻 /24 |
|---|---:|---:|---:|---:|
| 方盒 34×40 mm | 24 | 24 | 24 | 0 |
| 方盒 43×50 mm | 8 | 10 | 12 | 0 |
| 方盒 52×58 mm | 0 | 0 | 0 | 0 |
| 圆柱 40×47 mm | 18 | 18 | 18 | 0 |
| 圆柱 49×56 mm | 16 | 19 | 19 | 0 |

[种子 9480110 的 43 mm 方盒](holdout/204.xz)展示了角点证据的作用。135 g 样本在 (−8, −8) mm 偏差下，单点估计仅给轮廓留下 0.30 mm，多点给出 0.83 mm。后者在四个方向均通过 0.75 mm 检查。该组 140 g 样本同样恢复，145 和 155 g 均未被判轻。

新留出中，对齐、2 和 8 mm 的压力流分别覆盖 74、73、73 件。常规流分别覆盖 88、86、86 件。两种噪声下均无重判轻，也没有漏载中位数大于 5 g 时判轻的初态。108 次正常标定全部通过，单次反转全部恢复，内角持续失载、缺测或定位超预算时全部拒绝。零误判是本组观察结果，不能外推为硬件安全保证。

### 尚未覆盖的轻物

将 8 mm 压力流未覆盖的 47 件按漏载、称重、轮廓顺序归因，28 件实际漏载超过 5 g，13 件有效估重未通过判轻门槛，2 件读数不稳定，1 件在正确坐标下也未通过轮廓检查，仅 3 件受标定余量影响。最大方盒的 24 件轻物中有 22 件实际漏载。进一步提高覆盖应优先验证支撑范围和独立载荷观测，保留现有重量阈值。

### 原始样本回归

[PR #2](https://github.com/lhh010/robot-grasp-sim/pull/2) 的 300 条样本包含额外的 150 g 档，单独回放，不并入新留出。8 mm 压力流复现原二分 48/48 标定失败和固定扫描覆盖 74/120。新二分标定失败 0/48，单点覆盖 76/120，多点覆盖 78/120，重判轻 0/180。固定扫描原有的 74 件均保留。两组物体种子不同，不能将组间覆盖差归因于算法。

## 接口与复现

标准物标定在目标放置前完成。`read(x_mm, y_mm)` 接收相机相对坐标，返回实测 x、y 毫米值和局部克数，缺失时返回 `None`。一次标定失败不能回退到旧边界。目标筛选仅接收首帧原始深度、局部秤布尔判断和标定结果。

```python
from robot_grasp.so101 import probe_intervals, region_guard

region = probe_intervals.calibrate(old_center_mm, read)
vote = region_guard.decide(depth, local_light, region)
```

`vote` 为 `True`、`False` 或 `None`（弃权）。欲复核单点对照，调用 `calibrate(..., pool=False)`。这两种模式都不向执行器发出指令。原冻结实验的入口和默认行为保持不变。

在仓库根目录激活虚拟环境。原环境为 Linux x86_64、Python 3.12.3、NumPy 2.5.5、MuJoCo 4.1.0。先重放归档，需包含原 `scale_region`、`region_calibration`、`square_calibration` 数据。

```sh
python -m unittest -v tests.test_probe_intervals tests.test_probe_interval_replay tests.test_region_calibration tests.test_region_probe tests.test_region_trials tests.test_region_guard
python -m experiments.probe_intervals.run verify --split history
python -m experiments.probe_intervals.run verify
python -m experiments.probe_intervals.run verify --split holdout
sha256sum -c experiments/probe_intervals/archive.sha256
```

若重新采集，请使用尚不存在的目录。Linux 无窗口运行使用 `MUJOCO_GL=egl`、`OPENBLAS_NUM_THREADS=1`、`LP_NUM_THREADS=1`。开发未通过或冻结输入变化时禁止启动留出采集。

```sh
python -m experiments.probe_intervals.run prepare --root __pycache__/intervals
python -m experiments.probe_intervals.run collect --root __pycache__/intervals
python -m experiments.probe_intervals.run collect --root __pycache__/intervals --split holdout
python -m experiments.probe_intervals.run collect --root __pycache__/intervals --split history
```

每个编号文件为 XZ 压缩 JSON，保存同种子同几何的四档物理记录。编号是从零开始的首条索引。原始接触、首帧和动作字段沿用[方形区域格式](../scale_region/#归档与复现)。`cases.json.xz` 记录轮廓、称重、逐方向判定和漏载诊断，`summary.json` 保存每次标定、故障复核、分质量统计和配对区间。

本轮在 PR #2 提交 `2ddd83d` 上分批核对全部 886 项测试，869 通过，14 项因稀疏检出未包含可选归档而跳过，3 项原数值差异未通过。新增 11 项全部通过，原有 875 项状态逐名相同。[基线复现说明](../region_calibration/#复核记录)列出了加速度、双确认和杯把策略的差异。对照主线 `9df7988`，本实验沿用的 10 个探针、称重与深度模块文件未变化。未运行主线后续新增的整套测试。
