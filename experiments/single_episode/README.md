# v1.0-alpha.9 · SO-101 单物体抓放

在项目根目录用 PowerShell 运行。每次从相同场景分别执行固定 100 ms 加力（boost100）与冻结触觉模型（combined）。无需启动桌面演示。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m robot_grasp.so101.single_episode --shape box --width-mm 43 --height-mm 39 --case strips --out __pycache__/demo
& $py -m robot_grasp.so101.single_episode --case strips --blocked --out __pycache__/blocked
& $py -m robot_grasp.so101.single_episode --verify __pycache__/demo/episode.json.gz --out __pycache__/audit
```

- 方箱 box 为正方形底面，圆柱 cylinder 的宽度代表直径。宽度 20–80 mm，高度 18–80 mm。参数范围内仍可能被预检拒绝。
- 物理设置可选 60g_mu1.6、90g_mu1.0（默认）、110g_mu1.0。默认种子 6190001。深度模式可选 clean、transient、strips、sparse、permanent。blocked 只影响需要补拍的第四帧。permanent 始终缺测。
- summary.json 给出传感等待、补拍原因、预检和每个控制的结果。reason 描述补拍前判断，最终结果看 actions。episode.json.gz 保存原始曝光、状态、决策、接触记录和轨迹摘要。verify 复算视觉与控制判断，不重跑动力学，也不能从摘要还原逐步运动。

## [配对协议](PROTOCOL.md)与结果

[开发集](dev/summary.json)中方箱 6/8、圆柱 5/8 需要第四帧。[留出集](holdout/summary.json)使用独立的尺寸和种子，主动构造互补条带缺测。两种控制在下表中计数一致，严格成功率分母包含拒绝。

| 形状 | 补拍 | 完整时成功 | 继续缺测时成功 | 继续缺测时拒绝 | 两组平均传感等待 | 联合模型成功率变化及 95% 种子块区间 |
|---|---:|---:|---:|---:|---:|---:|
| 方箱 | 53/60 | 60/60 | 7/60 | 53 | 94.07 ms | −88.3 个百分点 [−96.7, −80.0] |
| 圆柱 | 45/60 | 60/60 | 15/60 | 45 | 86.70 ms | −75.0 个百分点 [−83.3, −65.0] |

第四帧继续缺测时，22 次成功均无需第四帧。98 次拒绝均未执行抓取。共 284 次留出集物理执行，无误接受、高载、碰撞或释放失败。等待按仿真曝光间隔统计。所测为静止刚体和指定缺测模式，不能据此估计自然失效率或两种控制在滑落时的优劣。五臂演示和默认权重保持不变。

## 后台复现

```powershell
foreach ($k in "dev","holdout") {
    & $py -m robot_grasp.so101.episode_check --split $k --read experiments/single_episode/$k --out __pycache__/audit9/$k
    & $py -m robot_grasp.so101.episode_check --split $k --collect --workers 4 --out __pycache__/new9/$k
}
```

第一条仅复核归档并重算汇总，第二条会重新仿真。每对检验前三帧与初态，未请求补拍时还要求两组动作和轨迹摘要相同。
