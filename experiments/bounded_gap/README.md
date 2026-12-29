# v1.0-alpha.29 · 允许跨过缺失的触觉采样

[协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [开发结果](dev/summary.json) · [独立留出](holdout/summary.json) · [历史复核](history/summary.json)

原控制保持不变。对同一放置轨迹做三种离线预警。两次送达的读数均须至少一指超过 2 N。中间只允许缺包，收到低载或阶段改变立即清空。第一包到决策时的最大年龄分别为 62、82 和 102 ms。逐例核对连续双包与 alpha.28 原检测器一致。

开发 32 个初态，未报警失败 2 次、正常松开 15 次，另 15 次原报警。独立留出 240 个初态全部执行，102 次原报警前均无新信号。以下为另外 138 个初态。

| 允许缺包 | 失败组命中 | 误警 | 失败组提前量不足 60 ms | 较原规则更早的失败案例 |
|---|---:|---:|---:|---:|
| 0 | 17/17 | 4/121 | 0 | — |
| 1 | 17/17 | 4/121 | 0 | 4 |
| 2 | 17/17 | 4/121 | 0 | 5 |

最多提前 60 ms。三组最短提前量均为 188 ms。12 个种子块重采样中，及时命中净变化和新增误警的 95% 区间均为 [0,0]。原规则已经没有短窗口，不能据此证明新规则能解决这类问题。

## 两次历史短窗口

原 alpha.28 留出 480 个初态中 4 次拒绝、207 次报警、31 次失败和 238 次松开。三组均命中 31 次失败，误警 4 次。以下数字是来源步骤，非到达时间。

| 物品 / 种子 | 连续双包 | 跨一缺包 | 结果 |
|---|---|---|---|
| 方箱 8450110 | 3601、3611 | 3501、3521 | 提前量从 8 到 188 ms，首包年龄 82 ms |
| 圆柱 8450112 | 3601、3611 | 3601、3611 | 仍只有 8 ms，首包年龄 62 ms |

圆柱在 3481、3541、3601 都有高载，但两段各缺 5 次采样，跨两包仍然无效。历史分析仅用于诊断。未改变控制策略。

## 复现

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
    & $py -m robot_grasp.so101.bounded_gap --split $k --read experiments/bounded_gap/$k --out __pycache__/audit29/$k
    & $py -m robot_grasp.so101.bounded_gap --split $k --out __pycache__/new29/$k --workers 4
}
& $py -m robot_grasp.so101.bounded_gap --split history --out __pycache__/audit29/history
& $py -m unittest tests.test_bounded_gap tests.test_dual_packet_evidence
```

第一条模块命令复算，第二条重新采集。历史模式只读原归档。
