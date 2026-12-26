# v0.90 · 抬升初段的失败预测

[冻结协议](PROTOCOL.md) · [模型](models.json) · [逐次预测](predictions.json) · [分组与区间](summary.json) · [原始执行](holdout/)

仅用 v0.89 开发集 256 次执行（73 次失败）训练。在 5 个新尺寸 × 12 个新种子配对验证，960 次均执行，261 次严格失败。每条轨迹只回放早期窗口给预测器，原控制器独立执行到结束。

| 输入 | Brier ↓ | 报警 | 成功误报 | 失败漏报 | 召回 |
|---|---:|---:|---:|---:|---:|
| 末帧任一侧失载规则 | 0.1417 | 171 | 23 | 113 | 56.7% |
| 深度几何、臂和指令 | 0.1458 | 192 | 63 | 132 | 49.4% |
| 加闭爪末段法向力 | 0.1450 | 172 | 51 | 140 | 46.4% |
| 再加抬升前 100 ms 法向力 | 0.1096 | 188 | 31 | 104 | 60.2% |

完整模型相对几何模型 Brier 减少 0.0362，按 12 个种子整块重采样，差值 95% 区间为 [−0.0433, −0.0287]，仅描述这些尺寸下的种子变异。相对末帧规则少漏 9 次，多误报 8 次。

**重箱盲区仍在。** Panda 漏报从 60 降到 28，SO-101 却从 72 增至 76。SO-101 的 100 g、摩擦 1.0、0.60 N 共 60 次全失败，四种方法都没有报警。理想双侧法向力也未使这些模型在固定阈值下识别此工况。先验证是否存在有效的替代动作，再考虑切向传感。保留旁路，不把预测改善当作抓取改善。

## 复现

Windows 项目虚拟环境，Python 3.12.10、NumPy 2.5.5、MuJoCo 4.1.0。仓库根目录执行，后两条读取仓库冻结权重，训练输出用于独立核对。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m robot_grasp.robots.early_grasp_risk --train --out __pycache__/train90
& $py -m robot_grasp.robots.early_grasp_risk --read experiments/early_grasp_risk/holdout --out __pycache__/audit90
& $py -m robot_grasp.robots.early_grasp_risk --collect --out __pycache__/rerun90 --workers 5
```

本机重新训练、重算的模型、预测和汇总分别与归档 JSON 字节一致。不同平台若数值库有差异，应对照逐次预测及分组计数。
