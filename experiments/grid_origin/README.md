# alpha.84 · 用响应格定位阵列中心

[预设协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [探针](probe.xz) · [开发](dev/summary.json) · [留出](holdout/summary.json)

**通过预设台架门槛。** 13 个独立标准球位置确定 16×16 感应格的横纵平移区间。留出 12 个设备的真实位置全部落在估计范围内。近邻和远邻合计覆盖 112/120，正确坐标也为 112/120，按种子重采样的差值区间为 [0,0]。双轴各错 10 mm 的旧坐标有 150/180 次重判轻，校准后为 0/180。

每场景 60 件轻物和 60 件重物。整区不做目标选格。混入指多计邻物超过 5 g，少读放行指漏掉目标超过 5 g 仍判轻。跳两格和缺失一次读数时每组全部弃权。

| 场景 | 方案 | 轻物判轻 | 重判轻 | 弃权 | 混入 | 少读放行 |
|---|---|---:|---:|---:|---:|---:|
| 清场 | whole | 58 | 0 | 4 | 0 | 0 |
| 清场 | correct | 58 | 0 | 4 | 0 | 0 |
| 清场 | stale | 57 | 50 | 9 | 0 | 104 |
| 清场 | calibrated | 58 | 0 | 4 | 0 | 0 |
| 近邻 | whole | 0 | 0 | 4 | 120 | 0 |
| 近邻 | correct | 54 | 0 | 8 | 10 | 0 |
| 近邻 | stale | 54 | 49 | 12 | 40 | 101 |
| 近邻 | calibrated | 54 | 0 | 8 | 10 | 0 |
| 远邻 | whole | 18 | 0 | 4 | 102 | 0 |
| 远邻 | correct | 58 | 0 | 4 | 0 | 0 |
| 远邻 | stale | 57 | 51 | 8 | 10 | 105 |
| 远邻 | calibrated | 58 | 0 | 4 | 0 | 0 |

开发 72 次，留出 360 次物理静置，未执行抓取。已知格距、轴对齐与 ±0.75 mm 定位误差界是前提。各设备共用同一套扫描，标定只复核平移。格号错两格和一次缺测仅是指定故障，不能保证识别所有偏差。

## 复现

[冻结版本 c6a1ea0](https://github.com/lhh010/robot-grasp-sim/tree/c6a1ea0/experiments/grid_origin) 中探针记录为元组，导出 JSON 后变成列表，导致内存等值校验失败。冻结清单按该提交的 Git 字节核对。后续仅把记录容器改成列表并加回归测试，未改动算法、归档或结果。使用最新 main 在项目根目录执行。重采可依次运行 smoke、collect 和 collect --split holdout，每次指定同一新 --root。

```sh
python -m robot_grasp.so101.grid_origin verify
python -m robot_grasp.so101.grid_origin verify --split holdout
python -m unittest tests.test_grid_origin
```
