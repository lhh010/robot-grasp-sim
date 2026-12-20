# SO-101 跨平台复现与回归测试

适用于 v0.24 至 v0.28 和 v0.41 至 v0.44。仓库保留每次实验发布时的原始数据和统计。复现时请把新结果写入独立目录，保留同一环境下的基线与候选结果。

## v0.44 重复角度探测复跑

沿用下节的 Windows 环境和进程配置，加入 [v0.44](so101_azimuth_support/) 后全量测试 167/167 通过。重新采集的 45 次探测中有 43 次成功，成败、失败原因和碰撞标志与 Linux 归档一致，但部分连续奖励值不同。使用新采集的数据拟合后，留出集归一化动作分量与归档的最大绝对差约为 0.01176。改用归档探测数据重新拟合时，全部 600 条连续动作的分量差均小于 10⁻⁷。

780 条留出记录中，3 条成败、4 条碰撞标志与归档不同。按下节五个字段筛出的 9 条差异记录均可用本机动作重放并复现本机判定。加入目标臂位姿项的三组成功次数为 53、50、52，去掉时为 52、50、52，每组 60 次。与归档一样，仅多成功 1 次。

## v0.41–v0.43 少样本迁移复跑

使用各实验报告中的命令从已有训练记录重新拟合并执行仿真，Windows 使用 Python 3.12.10、4 个工作进程和 `OPENBLAS_NUM_THREADS=1`。原 Linux 归档使用 Python 3.12.16。两端使用 MuJoCo 4.1.0 和 NumPy 2.5.5。合并前 Windows 全量测试 162/162 通过，包括旧杯把权重测试。各分支报告中的测试数保留原环境记录。

按种子、物品和策略配对，2,820 条记录的初始位置、偏航、观测误差及离散夹力选择一致。连续动作各分量最大绝对差小于 3 × 10⁻¹²。每个策略在 60 个场景中执行，多个策略共享场景。表中差异按字段分别统计，可重叠。

| 实验 | 策略评估记录 | 成败不同 | 碰撞标志不同 | Windows 复跑结果 |
|---|---:|---:|---:|---|
| [v0.41](so101_support_draws/) | 720 | 4 | 3 | 三组迁移成功 57、53、56 次，从零训练成功 58、41、54 次。 |
| [v0.42](so101_fixture_coverage/) | 960 | 7 | 2 | 集中迁移成功 60、53、60 次，分散迁移成功 60、59、60 次，平均提高 3.33 个百分点。 |
| [v0.43](so101_within_item_pose/) | 1,140 | 3 | 2 | 有无目标臂位姿交互项时，迁移均成功 60、59、56 次，从零训练均成功 59、60、43 次。 |

在成败、碰撞、原因、阶段、释放这五个字段中，至少一项不同的 29 条记录均用本机动作在新环境实例中单独重放，五项判定与本机批量结果一致。另用 Linux 归档动作重放 v0.41 的 4 条成败差异，其中 3 条保持 Windows 判定，1 条恢复 Linux 判定。现有证据无法将所有差异归因于推理精度。比较策略时应在同一环境中复跑整组对照。

## 在项目根目录运行

Windows PowerShell 使用项目的 Python 3.12 虚拟环境。首次运行可按[安装说明](../README.md#windows-启动)准备依赖。

~~~powershell
.\.venv\Scripts\python.exe -m unittest -v tests.test_fast_slip tests.test_mug_support_transfer
.\.venv\Scripts\python.exe -m unittest -v
~~~

Linux 或 macOS 可在已安装依赖的环境中用下列命令运行这两组无窗口测试。完整套件中的视觉测试另需可用的 OpenGL 环境。

~~~sh
.venv/bin/python -m unittest -v tests.test_fast_slip tests.test_mug_support_transfer
~~~

记录提交和运行环境有助于定位差异。以下命令假定当前 shell 已激活项目虚拟环境。

~~~sh
git rev-parse HEAD
python -c "import platform,sys,numpy,mujoco; print(platform.platform(), platform.machine(), sys.version, numpy.__version__, mujoco.__version__)"
~~~

## 三类核验

- **历史数据一致性**。[防滑测试](../tests/test_fast_slip.py)按物品、种子、扰动力度对齐 v0.22 测试集和 v0.24 开发集的 learned 记录。两件物品、八个种子、三档力度共 48 对，逐字段精确比较，并检查缺失与重复。
- **同一运行环境的轨迹一致性**。防滑测试对种子 4450103 重新运行 v0.22 和 v0.24 的基线。三档力度下，旧版输出的所有字段必须一致。另检查快速补力组和基线组触发前的状态摘要、扰动向量和动作。[支撑测试](../tests/test_mug_support_transfer.py)在种子 4950104 上重放 v0.27 与 v0.28 的 159 mm 终点轨迹，中心和偏移 31 mm 两组分别比较动作、状态摘要、峰值力、时长、释放和任务结果。
- **任务行为**。保留 0.65 N 下的防滑救回断言、杯身抓取的持续杯底支撑，以及杯把抓取先失去双指接触再撞桌的事件顺序。支撑测试还对照 v0.27 的归档种子、偏移、成功、直立放置和双指杯把接触标签。

`prefix` 是扰动触发前仿真积分状态及部分控制器变量的原始字节哈希。任一浮点数的末位变化都可能使哈希不同。接触仿真中的差异还可能累积到足以改变阈值判定。跨环境比较应逐项检查任务成败、接触部位、损伤和碰撞，不能从哈希差异直接推断控制器发生了变化。同机精确比较失败仍应作为回归排查。

## 独立复跑

以下命令使用已激活环境中的 Python。先运行开发集生成选择文件，再在同一输出目录运行对应留出集。v0.27 和 v0.28 使用不同目录，避免相互覆盖。命令会覆盖这些临时目录中同名的结果文件。

~~~sh
python -m robot_grasp.so101.fast_slip --split holdout --workers 4 --out __pycache__/repro24/holdout.json
python -m robot_grasp.so101.upright_mug_trial development --workers 4 --out __pycache__/repro27
python -m robot_grasp.so101.upright_mug_trial holdout --workers 4 --out __pycache__/repro27
python -m robot_grasp.so101.mug_upright_gate
python -m robot_grasp.so101.mug_support_transfer development --workers 4 --out __pycache__/repro28
python -m robot_grasp.so101.mug_support_transfer holdout --workers 4 --out __pycache__/repro28
~~~

配对时，v0.24 使用物品、种子、剂量及控制器模式。v0.27 使用种子、横移和抓取高度。v0.28 使用种子、横移和搬运终点高度。v0.25 和 v0.26 的独立步骤见[高度与方向扫描](grasp_geometry_stress/README.md)和[杯把接触验证](mug_footprint/README.md)。

## Windows 复核记录

本机使用 Python 3.12.10、NumPy 2.5.5、MuJoCo 4.1.0。下表记录了合并前在 Windows 上复跑留出集时观察到的差异。尚未定位到具体的平台、编译器或库版本原因。

| 实验 | 仓库记录 | Windows 重放 |
|---|---|---|
| [v0.24](fast_slip/README.md) 马克杯 0.65 N，基线与快速补力成功次数 | 11/20、19/20 | 12/20、19/20 |
| [v0.27](upright_mug/README.md) 杯身与把手目标直立放置 | 12/12、0/12 | 12/12、0/12 |
| [v0.28](mug_support_transfer/README.md) 把手目标在 159、95 mm 终点的双指把手接触次数 | 4/12、3/12 | 5/12、4/12 |

v0.24 的 240 条留出记录中有 1 条改变成败。v0.27 和 v0.28 的开发集与留出集合计 144 次，直立放置判定全部一致，部分接触标签及失败原因不同。两个版本在本次复跑中选出的诊断参数仍分别是横移 31 mm、抓取高度偏移 0 mm，以及搬运终点 95 mm。上述观察只覆盖这批场景。
