# alpha.79 · 四边标定和角点复核

[历史复验协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [独立确认协议](CONFIRM.md) · [确认清单](confirmation.sha256) · [标准物扫描](probe.xz)

**新批次 120/120 严格成功并释放，无碰撞、高载和告警。** 固定每指 0.95 N。下表中的判断均为离线回放，未据此降力。

沿用 [PR #1 的方形感应区](../scale_region/)，独立放置标准球，从四边各 20 个候选位置中选取名义边界附近各 12 个，另用 8 个角点区域读数检验。四方向错位各自查询 56 次，同一位置共用测量。边缘用单调开关拟合，任一角点与拟合结果不符则整批弃权。抓取前深度轮廓继续预留 3 mm。

| 样本 | 指标 | 正确坐标 | 每轴错 8 mm | 重标定 | 注入角点故障 |
|---|---|---:|---:|---:|---:|
| [历史留出](holdout/summary.json) | 轻物判轻 / 60 | 39 | 4 | 31 | 0 |
| 历史留出 | 重判轻 / 60 | 0 | 2 | 0 | 0 |
| 历史留出 | 全方向弃权 / 120 | 42 | 32 | 58 | 120 |
| [独立确认](confirm/summary.json) | 轻物判轻 / 60 | 39 | 3 | 33 | 0 |
| 独立确认 | 重判轻 / 60 | 0 | 1 | 0 | 0 |
| 独立确认 | 全方向弃权 / 120 | 42 | 26 | 54 | 120 |

每个初态只计一次。轻物需四种方向全判轻，重物任一方向判轻即误判。故障为一次内角低读。[历史开发](dev/summary.json)覆盖从 2/12 提高至 9/12。历史留出已知反例，单独看待。相对错位，按种子重采样的覆盖增量 95% 区间为历史 22–32 件、新批次 25–34 件。

新批次通过预设门槛，但仍比正确坐标少覆盖 6 件轻物。只更换抓取初态和测量噪声，共用仿真标定台。未测试旋转、内部坏点或真实硬件。下一步应检查非轴对齐区域，保留默认控制。

## 复现

在仓库根目录使用项目虚拟环境。前三条读取原始归档重放。若需重采，原历史实验模块按 scan、collect、collect --split holdout 三步指定同一新 --root。独立确认用已冻结的标准物扫描，运行 square_confirmation collect 时指定新的 --out 目录。

```sh
python -m robot_grasp.so101.square_calibration verify
python -m robot_grasp.so101.square_calibration verify --split holdout
python -m robot_grasp.so101.square_confirmation verify
python -m unittest tests.test_square_calibration
```
