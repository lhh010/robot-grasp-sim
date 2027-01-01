# alpha.86 · 在旋转网格上按目标轮廓选格

[协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [开发](dev/summary.json) · [留出](holdout/summary.json)

用深度前景沿旋转阵列两轴的投影 axes 代替外接框 box，再加入两个对角线方向得到 contour。所有可行角度的选格仍取并集。开发 72 次，近邻轻物覆盖 3→7→8/12。新留出 360 次，主方案通过门槛，零重判轻。未弃权时没有漏选真值轮廓要求的格。

留出每场景轻重各 60 次静置。混入指合入邻物载荷超过 5 g，少读放行指目标少读超过 5 g 仍判轻。三组共享设备种子，未执行机械臂抓取。

| 场景 | 方法 | 轻物判轻 | 重判轻 | 弃权 | 混入 | 少读放行 | 平均选格 |
|---|---|---:|---:|---:|---:|---:|---:|
| 清场 | box | 60 | 0 | 0 | 0 | 0 | 126.5 |
| 清场 | axes | 60 | 0 | 0 | 0 | 0 | 96.3 |
| 清场 | contour | 60 | 0 | 0 | 0 | 0 | 89.2 |
| 清场 | correct | 60 | 0 | 0 | 0 | 0 | 81.0 |
| 近邻 | box | 27 | 0 | 16 | 58 | 0 | 103.4 |
| 近邻 | axes | 44 | 0 | 6 | 28 | 0 | 92.5 |
| 近邻 | contour | 46 | 0 | 6 | 26 | 0 | 85.2 |
| 近邻 | correct | 48 | 0 | 4 | 28 | 0 | 79.3 |
| 远邻 | box | 54 | 0 | 0 | 18 | 0 | 126.5 |
| 远邻 | axes | 60 | 0 | 0 | 2 | 0 | 96.3 |
| 远邻 | contour | 60 | 0 | 0 | 2 | 0 | 89.2 |
| 远邻 | correct | 60 | 0 | 0 | 0 | 0 | 81.0 |

近邻轻覆盖增加 19 件，设备块重采样的 95% 区间为 14–24 件。混入减少 32 次，区间为减少 16–48 次。正确位姿 correct 只用于诊断。近邻仍有 26 次混入，远邻 2 次。所有记录窗口内两物体均无直接接触，未验证相互挤压时是否仍可靠。复用 [alpha.85 标准物扫描](../grid_rotation/probe.xz)，未独立验证真实硬件。

## 复现

在仓库根目录运行。重采请依次执行 smoke、collect 和 collect --split holdout，均使用同一个新 --root。

```sh
python -m robot_grasp.so101.contour_cells verify
python -m robot_grasp.so101.contour_cells verify --split holdout
python -m unittest tests.test_contour_cells
```
