# alpha.85 · 旋转阵列标定

[协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [开发](dev/summary.json) · [留出](holdout/summary.json)

25 个标准球位置为每个可能角度约束阵列中心。按 0.5° 间隔搜索，额外计入离散误差。把所有可能位姿需要的格子取并集。开发 72 次和留出 360 次均通过，12 个留出设备的真实位姿均被覆盖。只补平移共 58 次重判轻，可行域并集为 0 次。

留出每场景轻重各 60 次静置。混入指合入邻物载荷超过 5 g，少读放行指目标少读超过 5 g 仍判轻。三组共享设备种子，未执行机械臂抓取。

| 场景 | 方法 | 轻物判轻 | 重判轻 | 弃权 | 混入 | 少读放行 | 平均选格 |
|---|---|---:|---:|---:|---:|---:|---:|
| 清场 | whole | 58 | 0 | 4 | 0 | 0 | 256.0 |
| 清场 | translation | 58 | 20 | 4 | 0 | 40 | 81.7 |
| 清场 | correct | 58 | 0 | 4 | 0 | 0 | 120.1 |
| 清场 | calibrated | 57 | 0 | 6 | 0 | 0 | 130.3 |
| 近邻 | whole | 0 | 0 | 4 | 120 | 0 | 256.0 |
| 近邻 | translation | 52 | 18 | 6 | 26 | 36 | 78.8 |
| 近邻 | correct | 29 | 0 | 12 | 58 | 0 | 108.6 |
| 近邻 | calibrated | 21 | 0 | 14 | 74 | 0 | 117.7 |
| 远邻 | whole | 0 | 0 | 4 | 120 | 0 | 256.0 |
| 远邻 | translation | 58 | 20 | 4 | 2 | 40 | 81.7 |
| 远邻 | correct | 55 | 0 | 4 | 8 | 0 | 120.1 |
| 远邻 | calibrated | 53 | 0 | 6 | 16 | 0 | 130.3 |

近邻和远邻合计，已知位姿 correct 判轻 84/120，可行域 calibrated 判轻 74/120，种子块重采样的 95% 差值区间为 −16 至 −5 件。近邻损失 8 件。跳错两格或缺失读数时全部弃权。限于已知格距、朝向先验和 1 mm 定位误差界。下一步检验外接框的空角是否多选了邻物格。

## 复现

在仓库根目录运行。重采请依次执行 smoke、collect 和 collect --split holdout，均使用同一个新 --root。

```sh
python -m robot_grasp.so101.grid_rotation verify
python -m robot_grasp.so101.grid_rotation verify --split holdout
python -m unittest tests.test_grid_rotation
```
