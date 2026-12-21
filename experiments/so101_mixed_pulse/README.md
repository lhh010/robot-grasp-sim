# SO-101 / 已知马克杯 · 混合搬运扰动的提前预警 (v0.57)

[冻结协议](PROTOCOL.md) · [源码](../../robot_grasp/so101/mixed_pulse.py) · [v0.56 规则定义](https://github.com/lhh010/robot-grasp-sim/tree/v056-so101-preloss-shadow/experiments/so101_preloss_shadow)

v0.56 的 0.65 N 单一强扰动没有成功对照，所以不能估计这类场景里的误报。这里对每个新初态配对运行无扰动、三档较低扰动和两种搬运起点。对照是真实的 v0.20 SO-101 固定规则（0.435 N）以及本项目既有学习动作分别设 0.44 N / 0.46 N 下限。七种报警规则完全沿用 v0.56；报警不进入控制器。扰动力与夹力是仿真模型设定，不是真机规格。归档包含逐场景捕获、命令、仿真事件与结局。

首警必须在首次持续双侧脱夹前 40–150 ms 到达，按确认后的首次双侧脱夹时刻而非确认帧计。另列仅在失持后、触桌前到达的报警。误报分成功未脱夹和其他未脱夹失败。比较给定档位的**全部分配场景**；标为“已施加”的子集是描述性分组，不当做随机化总体。在已施加扰动的目标里，警报早于扰动开始的情况不算受扰后检测。两相位是指定的 0/10 ms，不代表所有相位。多次配对条件结果不是独立初态。

## 结果：84 次/策略，12 个独立杯初态

各格为严格直立放置，分母均为 12，含 1 个三策略共同的 IK 失败。0.45 N 在后段施加时，固定规则比同初态无扰动少 8 次严格成功，.44/.46 下限分别少 2/1 次。这是脉冲对各完整策略的配对影响，不能把固定规则与两档下限之间的差异完全归因于夹力。

| 策略 | 无扰动 | 0.15 N 早/晚 | 0.30 N 早/晚 | 0.45 N 早/晚 |
|---|---:|---:|---:|---:|
| v0.20 固定规则 | 11 | 11 / 11 | 11 / 11 | 7 / 3 |
| 学习动作 + .44 N | 10 | 10 / 10 | 10 / 9 | 10 / 8 |
| 学习动作 + .46 N | 10 | 10 / 10 | 10 / 10 | 10 / 9 |

各策略分配 72 个带扰动条件，66 个完整施加；其余各 6 个是同一 IK 初态的 6 个未施加条件。实际施加组共 198 条，其中 19 条在扰动开始后出现脱夹（9 个独立初态），6 条在脉冲前已脱夹，170 条成功且无脱夹，3 条是其他无脱夹失败。0.45 N 后段的损伤数为 5 / 1 / 1，碰撞为 4 / 2 / 1（同表顺序）；不可泛化到别的力向、形状或真机。

| 已施加组在 40 ms 观测延迟下 | v0.20 固定规则 | .44 N | .46 N |
|---|---:|---:|---:|
| 扰动后脱夹 | 12 | 4 | 3 |
| 成功且未脱夹 | 54 | 57 | 59 |
| 载荷规则及时预警（任一相位） | 0 | 0 | 0 |
| 载荷规则成功组误报（任一相位） | 29 | 19 | 11 |

在 40/60 ms 延迟下，六种传感规则都没有在要求窗口内提前报中这 19 条。时钟基线 40 ms 命中 1 条，但误报全部 170 条成功对照。载荷规则零延迟下在固定规则的 12 个扰动后脱夹中命中 3 个，两个相位都命中为 0；单看滑移在成功对照全部误报。双侧脱夹规则在 40 ms 延迟下对全部 25 条带扰动条件的脱夹记录有 24 条在失持后、触桌前到达（含先于扰动的脱夹），仍不是提前预警。没有足够依据接入自动补力。

独立无扰动回归（12 初态 × 5 物品）原学习动作成功 52/60，固定规则 53/60；马克杯 5/12 对 10/12。这是无力下限的原学习动作，不是主实验里的 .44/.46 候选。四个非杯物品只跑了回归，不得推断其受扰鲁棒性。

## 复现

在仓库根运行。Linux 云端环境为 Python 3.12.16 / MuJoCo 4.1.0 / NumPy 2.5.5。Windows PowerShell 示例（归档重算无需运行仿真）：

~~~powershell
$exe = '.\.venv\Scripts\python.exe'
$d = 'experiments\so101_mixed_pulse'
foreach ($split in 'dev','holdout','regression') {
    $files = @(Get-ChildItem "$d\$split-*.json.gz" | ForEach-Object FullName)
    & $exe -m robot_grasp.so101.mixed_pulse $split --read $files --out "out\mixed-replay-$split"
}
$holdout = @(Get-ChildItem "$d\holdout-*.json.gz" | ForEach-Object FullName)
& $exe -m experiments.so101_mixed_pulse.paired $holdout --out out\mixed-paired.json
& $exe -m unittest tests.test_mixed_pulse tests.test_preloss_shadow
~~~

去掉 `--read` 即重跑对应仿真。每组 `summary.json` 对应归档 `<split>_summary.json.gz` 解压后的内容。文件 `paired_deltas.json` 按种子块重采样 4000 次，每个种子等权、两个时点平均，列出相对无扰动的百分点变化与描述性 95% 区间。MuJoCo 跨平台不保证逐步一致，归档重放与重新模拟是不同的核验层次。

## 验证

开发、留出与无扰动回归共三份归档的汇总均逐字节重算一致；定向测试 11/11。全量 `python -m unittest` 运行 219 项，218 通过。唯一失败是旧的杯把权重对比 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，最大绝对差 `0.00401751`，在同一环境切回未改动的 `22a08aa` 单独运行 `python -m unittest tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` 得到相同差异。
