# v0.99 · 受扰多帧触觉风险回退

[协议](PROTOCOL.md) · [训练权重](train/model.json) · [校准与冻结阈值](calibration/model.json) · [留出明细](holdout/summary.json) · [在线轨迹核对](parity.json)

SO-101 在 100 ms 按原规则决定是否立即加力。其余轨迹到 180 ms 时，两个逻辑回归模型分别使用切向时序、切向加双侧法向时序，估计保留低档相对固定 100 ms 加力的退步风险。少于三帧一律加力。训练中符合晚期选择条件的 3304 条信道样本里只有 35 条风险标签为正，均由 96 个物理工况衍生。独立 96 组校准选定阈值 0.025 和 0.01。冻结文件 SHA256 为 `18cd1085252b0202bc56473e661b6f73557c1b439ba9e58586ccd4504f34de77`。

## 留出结果

5 种新尺寸 × 12 个新种子 × 6 种物理条件 = 360 组，实际执行 1080 条固定轨迹。训练及校准另有 576 条。预检无拒绝。低档、100 ms 加力和 180 ms 加力分别严格成功 257、360、360 次。每组使用 128 次相同信道抽样，重放分母为 46080，不等同于独立物理轨迹数。

| 策略 | 严格失败 | 新增碰撞 | 新增高载 | 新增释放失败 | 平均法向积分 N·s |
|---|---:|---:|---:|---:|---:|
| 固定 100 ms | 0 | 0 | 0 | 0 | 6.58156 |
| 固定 180 ms | 0 | 0 | 0 | 0 | 6.54199 |
| v0.98 两阶段 | 27 | 23 | 27 | 27 | 6.13818 |
| 保守峰值规则 | 2 | 2 | 2 | 2 | 6.30951 |
| 切向模型 | 9 | 9 | 9 | 9 | 6.20176 |
| 切向加法向模型 | 0 | 0 | 0 | 0 | 6.37688 |

相对 100 ms 固定加力，联合模型平均积分差 −0.20468 N·s，约 −3.11%，按种子块重采样的 95% 分位区间为 [−0.20944, −0.20021] N·s。联合模型保留低档 4953 次，早加力 33522 次，晚加力 7605 次。相较原两阶段救回 27 次，但付出了更高载荷。风险项可重叠。不能由法向积分推断真实破损，零退步也只限本批刚性箱和给定通道。默认控制不变。

## 复核与重跑

每个模型按动作首次出现选择三个例子，额外执行六次在线决策。六次均与查表使用的路径、完整轨迹摘要、传感记录和结果相符。六例来自同一初态，用来检验程序一致性，不计入泛化结果。模型和汇总在本机重算逐字节一致。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$d = "experiments/so101_multiframe"
$o = "__pycache__/audit99"
& $py -m robot_grasp.so101.multiframe --split train --read $d/train --out $o/train
& $py -m robot_grasp.so101.multiframe --split calibration --read $d/calibration --model $o/train/model.json --out $o/calibration
& $py -m robot_grasp.so101.multiframe --split holdout --read $d/holdout --model $o/calibration/model.json --out $o/holdout
& $py -m robot_grasp.so101.multiframe_online --out $o/parity.json
```

需要重跑物理采集时，将前三条的 `--read 路径` 改为 `--collect --workers 5`，使用新的输出目录。在线对照命令读取仓库归档，跨平台轨迹摘要可能因数值实现不同而变化。
