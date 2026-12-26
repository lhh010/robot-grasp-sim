# v0.91 · SO-101 低摩擦重箱

[冻结协议](PROTOCOL.md) · [开发数据](dev/) · [留出数据](holdout/) · [留出分组及逐对计数](holdout/summary.json)

固定 100 g 刚性箱、指箱摩擦 1.0。开发 16 个初态、留出 60 个初态分别重放四种动作，共 304 次。两组都只有夹力为 0.75 N 的两种动作全部通过。下表为留出计数，每行分母 60，无拒绝或指桌接触。每个初态四次都能抬起。

| 抬升 | 夹力 N | 严格成功 | 异常碰撞 | 首次在搬运 / 放置 | 释放失败 | 单指 >2 N |
|---|---:|---:|---:|---:|---:|---:|
| 原曲线 | 0.60 | 0 | 60 | 29 / 31 | 38 | 37 |
| 原曲线 | 0.75 | 60 | 0 | 0 / 0 | 0 | 0 |
| 五次曲线 | 0.60 | 0 | 59 | 24 / 35 | 40 | 40 |
| 五次曲线 | 0.75 | 60 | 0 | 0 / 0 | 0 | 0 |

原轨迹加力恢复 60 次，未引入新风险事件。只改曲线时消除 1 次碰撞，却新引入 9 次高载和 8 次释放失败，分别消除 6 次。风险类别可以重叠。四种动作事后并集 60/60，与固定 0.75 N 持平。结果支持在其他条件对照加力，并未验证高夹力对易碎品安全。保持原轨迹和默认控制不变。

## 本机复现

Windows，项目虚拟环境。以下重算使用归档数据，重新仿真写入另一目录。本机两份汇总复算与归档逐字节一致。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
  & $py -m robot_grasp.robots.heavy_lift --split $k --read experiments/heavy_lift/$k --out __pycache__/audit91/$k
  & $py -m robot_grasp.robots.heavy_lift --split $k --collect --workers 5 --out __pycache__/rerun91/$k
}
```
