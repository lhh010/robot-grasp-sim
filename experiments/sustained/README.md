# v1.0-alpha.27 · 持续高载预警

[冻结协议](PROTOCOL.md) · [校验值](frozen.sha256) · [开发](dev/summary.json) · [留出逐例结果](holdout/summary.json)

**不采用三包等待。** 在完全相同的 SO-101 轨迹上复算两种预警，没有修改机械臂动作。沿用 alpha.25 的原始执行与失败复核。采样间隔 20 ms，传感延迟 40 ms，首个可用控制步还需 2 ms。丢包或回落到阈值以下都会打断连续计数。两包实现与 alpha.26 逐例核对。

8 个开发初态执行 12 次，未报警失败 2 次。两包命中两次，三包漏掉一次。120 个独立留出初态执行 136 次，无拒绝或提前停止，52 次原报警前均未触发新信号。下表为余下 68 个初态。

| 留出指标 | 连续两包 | 连续三包 |
|---|---:|---:|
| 失败组命中 | 8/8 | 8/8 |
| 成功组误警 | 2/60 | 1/60 |
| 失败组最短提前量 | 168 ms | 48 ms |
| 低于 60 ms 的失败案例 | 0 | 1 |

三包减少 1 次误警，按种子块重采样的 95% 区间为 [0,3] 次。两组没有新增留出漏检，但三包出现短窗口，并在开发集遇到漏检。结果仅说明预警时机，不代表提前开爪就能安全放置。下一步优先研究在双包到达时已知的证据，避免单纯延长等待。

## Windows 复现

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
    & $py -m robot_grasp.so101.sustained --split $k --read experiments/sustained/$k --out __pycache__/audit27/$k
    & $py -m robot_grasp.so101.sustained --split $k --out __pycache__/new27/$k --workers 4
}
& $py -m unittest tests.test_sustained tests.test_place_preload
```

第一条模块命令只重算存档，第二条重新运行仿真。
