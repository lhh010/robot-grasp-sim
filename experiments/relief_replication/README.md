# v1.0-alpha.24 · 新种子下的卸载时序复验

[协议](PROTOCOL.md) · [校验值](frozen.sha256) · [开发集](dev/summary.json) · [独立种子](holdout/summary.json) · [补充诊断](lag.json)

**没有触发卸载，无法估计越界前的反应时间。** 本轮复用五组尺寸与质量，改变初始位姿和触觉扰动。开发 10 个、留出 60 个初态，各跑原控制、2 mm、1 mm，共 210 条物理轨迹。没有拒绝。三组记录在相同初态下完全一致。历史移动越界仍未解决，保持原控制。

## 留出集每组结果

| 物品 | 报警中止 | 安全退出 | 原释放窗口失败 |
|---|---:|---:|---:|
| 方箱 35 × 32 mm，135 g | 7 | 6 | 5 |
| 方箱 55 × 57 mm，145 g | 7 | 6 | 3 |
| 方箱 49 × 50 mm，145 g | 11 | 10 | 1 |
| 圆柱 56 × 58 mm，145 g | 1 | 1 | 0 |
| 圆柱 45 × 47 mm，145 g | 10 | 8 | 2 |
| 合计 | 36 | 31 | 11 |

各组严格成功 13/60，碰撞 5 次，高载 16 次。两种候选相对原控制安全退出净变化均为 0 次，种子块区间 [0, 0]。该结果只反映动作未执行。没有观察到可以比较的卸载后移动。汇总的计数器中，未出现的事件键省略。

## 补充诊断 · 原评分截止后的持续分离

审阅留出结果后追加，未用于更改预注册指标。36 个中止场景在释放末都已松开，11 个释放失败均来自未报警组。用原控制条件复跑这 11 个初态的全部三组，新增 33 条诊断轨迹，移除诊断字段后逐字节核对原归档。每 2 ms 记录实际指物间距与双指法向力总和，检查间距 >1 mm 且合力 <0.01 N 的第一步和此后不再失效的第一步。

全部 11 次在截止时同时不满足两项条件。首次满足后都保持分离至退出末，延迟 188–336 ms，中位 246 ms。3 个 35 mm 方箱场景存在碰撞。退出末已分开不能改写此前失败，也未证明等待可以解决问题，因为退出时机械臂在运动。下一步应区分退臂运动、放置预载和松爪驱动的作用。

## 复现

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
    & $py -m robot_grasp.so101.relief_replication --split $k --read experiments/relief_replication/$k --out __pycache__/audit24/$k
    & $py -m robot_grasp.so101.relief_replication --split $k --out __pycache__/new24/$k --workers 4
}
& $py -m robot_grasp.so101.release_lag --read experiments/relief_replication/lag.json.xz --out __pycache__/audit24
& $py -m robot_grasp.so101.release_lag --out __pycache__/new24
& $py -m unittest tests.test_relief_replication
```

带 read 的命令复核原归档，其他模块命令执行仿真。补充诊断按原留出集逐条比对，跨平台动力学差异会使检查中止。
