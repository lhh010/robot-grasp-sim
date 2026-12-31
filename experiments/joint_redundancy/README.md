# alpha.65 · 早期负载包重发

[协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [执行一致性](smoke.json) · [原始开发资料与汇总](dev/summary.json)

三份和六份都消除了这批开发样本的缺包弃权，但两者均未达到压力流 12/24 的轻物覆盖门槛。原固定档执行 48/48 严格成功，零碰撞、报警、高载，全部释放。三种传输方案共享这 48 次物理执行，不实际降档，未运行独立留出。

## 抬升后 240 ms

每格为 24 件轻物中的正确识别数 / 24 件重物中的误判数 / 48 件物品中的弃权数。均采用修正中位数加裕量。

| 信道 | 单份 | 三份 | 六份（预定主方案） |
|---|---|---|---|
| 主流 | 4 / 0 / 16 | 16 / 0 / 0 | 16 / 0 / 0 |
| 压力 | 4 / 0 / 16 | 11 / 0 / 0 | 10 / 0 / 0 |
| 漂移 | 4 / 0 / 16 | 12 / 0 / 0 | 11 / 0 / 0 |
| 理想 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| 参考期完全缺失或污染，各自 | 0 / 0 / 48 | 0 / 0 / 48 | 0 / 0 / 48 |

从最初接近到判断截止，按每帧最多 1、3、6 份、起始时仅打包已有源记录计，48 次累计发送 8928、26640、52848 份，约为单发的 1、2.98、5.92 倍。包括尚在传输的记录，不计帧头。增加样本会改变中位数和离散度，不能保证判轻次数单调上升。同几何同种子四个初态共用随机流，覆盖 12 组丢包序列。无法据此推断真实无线网络表现。

## 复现

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest tests.test_joint_redundancy tests.test_early_joint_load
& $py -m robot_grasp.so101.joint_redundancy verify
& $py -m robot_grasp.so101.joint_redundancy smoke --root __pycache__/joint_redundancy
& $py -m robot_grasp.so101.joint_redundancy collect --root __pycache__/joint_redundancy
```

重新采集使用新目录。单发的评分和时钟逐初态对照 alpha.64。原始 trace 布局见 [alpha.63](../joint_load/)。
