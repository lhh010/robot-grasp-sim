# v1.0-alpha.60 · 开爪零偏校准与物理承重保守筛选

> 合并复核勘误：alpha.58–62 共用的固定档控制在闭合前 180 步爬升至 0.60 N，抬升首步切到 0.95 N。部分冻结协议把内部过渡赋值 0.85 N 写成实际闭合力，原文保留。可从项目根目录执行 `python -m experiments.ordered_tactile.check_drive` 逐步验证双指驱动。


**未准入（开发负结果）。** 沿着独立 [alpha.59 有符号切向承重](https://github.com/lhh010/robot-grasp-sim/tree/v10-alpha59-axial-tactile/experiments/axial_tactile)，本轮验证能否通过已到达的开爪接近触觉包估计零偏，在高噪声下保留轻物覆盖、避免重判轻。固定 0.95 N，不改变原控制器，无真机或实际降档。

## 实验设置

128 个实际新配置（80 训练 + 48 开发），两组均全部严格成功、零碰撞、零高载（>10 N）、全部释放。64 对表面共享视觉门控和路径，对每个配置核验原闭合及高档驱动力。另有一对完整原控制/观测器仿真逐字段相等，2 次额外执行不计入训练和开发。独立 240 留出配置已预定义，但开发闸门未通过，**实际留出执行 0 次**。

复用上一轮观测器和固定驱动采集代码，不复制旧归档或模型。记录所有 pad 接触（不按物体/桌面身份筛选），有符号垂直力、腕部位置和实际开度通过同一求解/积分时钟采集。所有模拟传感流的噪声与缺包均不使用质量或表面标签。只用最初 400 ms 开爪接近阶段、按时间合法到达的包计算每侧切向/总垂直中位零偏；如果参考包不足、相位错误、测得载荷大或离散度大，则整组参考拒绝，不选择性剔除数据。无真值输入、未来修正或额外干预。

预声明传感流：40 ms 额外延迟及缺包主流、双倍剪切/垂直/加速度噪声和偏置的独立压力流、另加线性每侧零漂移的高噪声流，以及在最初参考窗口注入可见法向/切向附加读数的污染流。污染是模拟传感读数，不是物理接触试验。详见 [协议](PROTOCOL.md)。

直接表观质量使用总垂直力 / max(2, 9.81+腕加速度)。比较原始和校准的中位质量，另比较上界分数（中位质量 + 半 IQR，校准版另加参考重复性 SE 的 2 倍换算质量），固定 145 g 中点阈值。SE 是启发式余量而非认证的置信区间。诊断近邻也比较 raw/zeroed，16 维相同特征，训练仅主流、开发主流零重判轻标定；压力和漂移复用主流模型。

## 开发：+400 ms

每格为「轻物覆盖 / 重物误判为轻物」，每组各质量 24 个。这是开发数据，并不是独立留出泛化成绩。

| 传感流 | 原始中位 | 校准中位 | 原始上界 | 校准上界（主方案） | 原始近邻 | 校准近邻 |
|---|---:|---:|---:|---:|---:|---:|
| 主流 | 22/0 | 22/2 | 17/0 | 12/0 | 23/0 | 22/0 |
| 高噪压力 | 18/0 | 18/2 | 10/0 | 5/0 | 18/0 | 17/2 |
| 漂移压力 | 16/4 | 18/6 | 6/0 | 2/0 | 8/0 | 11/2 |
| 污染 | 20/0 | 0/0 | 12/0 | 0/0 | 18/0 | 0/0 |

参考接受主流 44/48（4 缺测）、压力 48/48、漂移 40/48（8 缺测）；48/48 可见污染参考被载荷门控拒绝，未声称对隐蔽污染有效。三种无注入流中校准上界均 0 重判轻，但压力/漂移轻物覆盖仅 5/24 与 2/24，低于预定 12/24 和 6/24；原始上界安全覆盖为 10 和 6，校准无收益。主流也由 17 减至 12。未满足开发闸门（主方案四路安全/覆盖规则、至少一项较原始改善），不得改用诊断规则或 +200 ms 补救。

+200 ms (诊断) 原始/校准上界的主流 4/0→4/0、高噪 16/12→16/12、漂移 8/6→4/2，较早时刻的重判轻风险仍高。完整逐场景票数、有效性、每表面结果见 dev/summary.json。

## 失败归因与下一步

相同有效参考的配对上，主流 155 g 表观质量误差第10/90分位由 -6.60/+12.90 g 收窄到 -2.45/+5.08 g；压力流反而由 -6.05/+15.44 g 扩为 -7.81/+19.41 g。压力参考的中位 SE 约 0.039 N（上界附加约 8 g），噪声不稳定使上界过于保守；漂移的 155 g 中位误差由 +3.16 g 变为 +4.87 g。配对结果在 audit.json 中，无基于这些数据再调阈值。

事后仅诊断（不参与门槛）：48 个开发配置的最初 960 个参考源样本实际全在接近相位、未扰动 pad 三分量为零；而每条轨迹实际还有约 80 个接近采样及 53 个下降采样，直到源步 1321（2.642 s）均无真实 pad 力。当前参考止于 0.4 s，距离抬升 +400 ms 约 3.46 s；后段开爪阶段或能提供更多、更新的参考。下一轮在独立新种子与几何，先验证**闭爪前较晚的可测零偏参考及有界漂移估计**，保持原门控/相位，显式检测污染、缺包、参考年龄；不要由本次未扰动的零值强制假定未来场景无接触。与原始、早期参考固定同样的压力测试，冻结后再进入新留出。若仍无安全覆盖收益，停止该候选，不发低档命令。

## 复现

项目根，Linux headless MuJoCo 4.1.0/numpy 2.5.5、EGL。建议指定临时输出目录，避免覆盖已公开归档。

```bash
python -m unittest tests.test_tactile_zero tests.test_rigid_drive tests.test_surface_drive tests.test_tactile_timing
python -m robot_grasp.so101.tactile_zero verify
python -m experiments.tactile_zero.audit
sha256sum -c experiments/tactile_zero/frozen.sha256

ROOT=__pycache__/tactile_zero
python -m robot_grasp.so101.tactile_zero smoke --root "$ROOT"
python -m robot_grasp.so101.tactile_zero collect --split train --root "$ROOT"
python -m robot_grasp.so101.tactile_zero collect --split dev --root "$ROOT"
python -m robot_grasp.so101.tactile_zero compact --split train --root "$ROOT"
python -m robot_grasp.so101.tactile_zero compact --split dev --root "$ROOT"
python -m robot_grasp.so101.tactile_zero freeze --root "$ROOT"
python -m robot_grasp.so101.tactile_zero verify --root "$ROOT"
python -m experiments.tactile_zero.audit --write --root "$ROOT"
```

归档按种子压缩、完全保留原始逐场景观测。精确重建模型、校准、开发摘要和配对归因；holdout collect 已核验 gate=false 时拒绝，未执行留出。

## 回归

新增 8 项、定向 20/20 通过。同一主线 SHA 5d7bdfc 在 alpha.58 的 [基线日志](https://github.com/lhh010/robot-grasp-sim/blob/v10-alpha58-ordered-tactile/experiments/ordered_tactile/tests/base.log) 为 711 项、710 通过；本轮完整 719 项、718 通过。唯一失败仍是原有 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，错误详情逐字相同（55/120 元素，最大绝对差 0.00401751），未修改该测试或容差，无新增回归；不宣称全绿。见 [完整](tests/full.log) 与 [定向](tests/focused.log)日志。
