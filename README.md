# 五机械臂桌面抓取仿真 · v0.28

用 MuJoCo 对比 Panda、PiPER、UR5e、WidowX 250S 和 SO-101 在同一张桌面上的抓取表现。可以切换机械臂、物品和策略，观察双指接触力、搬运和释放过程。模型与训练权重随仓库提供，演示无需重新训练，也不连接真实硬件。默认窗口沿用 v0.20 的五臂控制，v0.24 至 v0.28 的 SO-101 实验单独运行。

[Windows 启动](#windows-启动) · [跨平台复现与回归测试](experiments/REPRODUCIBILITY.md) · [演示快捷键](#v020-五机械臂演示) · [配对实验与截图](experiments/transfer/README.md) · [模型来源及许可证](model/SOURCES.md) · [历史实验](#历史实验)

| WidowX 250S | SO-101 + Parallel80 |
|---|---|
| ![WidowX 250S 搬运马克杯](experiments/transfer/wx250s.png) | ![SO-101 搬运马克杯](experiments/transfer/so101.png) |

## Windows 启动

安装 64 位 Python 3.12。克隆仓库或解压 ZIP 后，在含有 `run.ps1` 的目录打开 PowerShell。启动脚本会创建项目内的 `.venv` 并安装依赖。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

这里的执行策略只用于新开的 PowerShell 进程，不修改系统设置。若不想用启动脚本，也可手动运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe grasp.py
```

首次安装需要联网。默认打开 Panda、方块和规则控制，种子为 42。按 **G** 开始，再按 **G** 从头重播。按 **Esc** 退出。用 `grasp.py --classic` 可打开 v0.1 原版窗口。

## v0.28 SO-101 把手支撑放置排查

区分持杯时的杯底支撑与脱夹后的撞桌。仅降低搬运终点未改善新场景的直立放置。[配对记录和代码](experiments/mug_support_transfer/README.md)。

## v0.27 SO-101 马克杯直立放置对照

加入独立的杯底着桌和姿态判据。新场景里把手夹持可复现，但未通过完整直立放置。[判据、对照和复现代码](experiments/upright_mug/README.md)。

## v0.26 SO-101 马克杯实际接触验证

记录双指受力的部位，区分朝把手移动和实际夹住把手。固定姿态的横移未建立双指把手夹持。[无扰动对照与复现代码](experiments/mug_footprint/README.md)。

## v0.25 SO-101 强扰动抓姿排查

固定夹力控制时，扫描抓取高度和夹持方向。1 N 扰动下未找到可推广的偏移，保留原策略。[方法、逐场景记录和独立基线](experiments/grasp_geometry_stress/README.md)。

## v0.24 SO-101 快速防滑对照

在 0.65 N 扰动下，马克杯完整放置在归档实验中由 11/20 增至 19/20，在 [Windows 复跑](experiments/REPRODUCIBILITY.md#windows-复核记录)中由 12/20 增至 19/20。1 N 下两种物品仍未成功。实验不改变默认控制器。[方法、限制与配对结果](experiments/fast_slip/README.md)。

## v0.23 SO-101 低悬停可达性实验

只在原轨迹的接近或抬升无法求解时，尝试较低的悬停与抬升高度。独立统计放置成功、碰撞、掉落和挤压损伤。默认轨迹不变。见[实验方法、回放与配对结果](experiments/hover_reachability/README.md)。

## v0.22 SO-101 防滑扰动对照

用相同抓取轨迹和触发状态，对比夹爪有无实时防滑补力。[实验与复现方法](experiments/slip_stress/README.md) · [留出对照](experiments/slip_stress/scores.md)。该版本新增评测，不更换默认策略。

## v0.21 连续抓取与 SO-101 少样本迁移

新实验学习接近偏航、抓取高度、力度设定和滑移补力增益。原 v0.20 入口和权重保留。查看[方法、命令和数据划分](experiments/continuous_transfer/README.md)与[配对结果](experiments/continuous_transfer/scores.md)。不加 --continuous 时，演示仍运行 v0.20。

## v0.20 五机械臂演示

在同一个 3D 窗口里切换五台机械臂。切换会停止当前动作并回到同一种子和物品的初始状态。可点击按钮，也可用以下快捷键。

| 按键 | 操作 |
|---|---|
| 1 / 2 / 3 / 4 / 5 | Panda / PiPER / UR5e / WidowX 250S / SO-101 |
| P | 规则、共享 PPO、独立 PPO、留一迁移 PPO 循环切换，按 G 运行 |
| 左右方向键或 Tab | 切换方块、弹性球、水瓶、鸡蛋、马克杯 |
| G / 空格 / R | 开始或重播 / 暂停与继续 / 重置 |
| N / E | 下一个场景 / 切换模拟定位误差 |
| F / C / V | 跟随物体近看 / 恢复默认视角 / 俯视 |
| 左键拖动 / 右键拖动 / 滚轮 | 旋转 / 平移 / 缩放 |

### 复现一次鸡蛋抓取

在项目根目录运行以下命令，打开 WidowX 250S 的留出场景。窗口中的 WX250S 对应这台机械臂。

```powershell
.\.venv\Scripts\python.exe robot_view.py --robot wx250s --item egg --seed 4300000
```

1. 按 **E** 切到 Pose error，再按 **G** 运行规则控制。该样本的接触峰值达到 1.0004 N，超过鸡蛋的 0.78 N 损伤阈值。
2. 按一次 **P** 切到 SHARED，保持定位误差开启，再按 **G**。共享策略在同一场景中完成放置，接触峰值为 0.7489 N。

上方的 0.435 N 和 0.500 N 是两次运行的目标夹持力。下方的 Peak 是仿真测得的单指接触峰值。两者受接触过程影响，目标值更高也可能出现更低的峰值。此例来自[测试记录](experiments/transfer/test.json)。

### 五台机械臂的配对结果

每种策略测试 5 台机械臂 × 5 种物品 × 12 个留出场景。各组使用相同的位置和偏航误差。表中的损伤次数包含在失败次数内。

| 窗口策略 | 训练数据 | 成功 | 成功率 | 损伤次数 |
|---|---|---:|---:|---:|
| RULE | 固定夹持力，无需训练 | 267/300 | 89.0% | 25 |
| SHARED | 五台共同训练一个策略 | 274/300 | 91.3% | 18 |
| INDEPENDENT | 每台用自己的数据单独训练 | 270/300 | 90.0% | 20 |
| TRANSFER | 每次只用其余四台训练，直接测试第五台 | 246/300 | 82.0% | 35 |

共享 PPO 比独立 PPO 多成功 4 次，样本规模有限。SO-101 在共享训练时成功 52/60，留一迁移时为 34/60。详见[分机械臂结果](experiments/transfer/scores.md)。

v0.20 的 PPO 在抓取前选择一次夹持力，轨迹由逆运动学与规则控制生成。定位误差为人工模拟。连续触觉控制和 RGB-D 感知有各自的实验入口。SO-101 与 UR5e 使用项目的 Parallel80 夹爪，WidowX 使用加长的仿真指垫，结果仅适用于这些仿真配置。

### 无窗口验证与训练

```powershell
# 检查抓取、训练划分、模型权重和配对记录
.\.venv\Scripts\python.exe -m unittest test_robot_bench test_transfer_ppo
# 用已有权重重新评测四种策略，会覆盖 test.json 和 scores.md
.\.venv\Scripts\python.exe transfer_ppo.py test --workers 4
# 隐藏窗口验证五台机械臂的共享策略和渲染，需要 OpenGL
.\.venv\Scripts\python.exe robot_view.py --smoke --item mug --out __pycache__/smoke
```

[完整复现步骤](experiments/transfer/README.md#复现与演示)列出了采集、训练和评测命令。`run.ps1 -Headless` 只运行原版 Panda 方块回归。

## 历史实验

| 任务 | 实验与报告 |
|---|---|
| 三机械臂规则基线 | [v0.19 抓取对照](experiments/arms/README.md) |
| 马克杯操作 | [v0.18 柔顺指尖与分阶段 PPO](experiments/compliant/README.md) · [v0.17 杯耳穿入](experiments/threading/README.md) · [v0.16 多方向抓取](experiments/directional/README.md) |
| 日用品识别与采样 | [v0.14–0.15 正式结果](#正式训练与部位采样结果) · [日用品与马克杯报告](experiments/household_comparison.html) |
| 材质与损伤风险 | [自适应探索](adaptive_comparison.html) · [主动触觉](active_comparison.html) · [风险预测](risk_comparison.html) |
| 多物体抓取 | [联合 PPO](joint_comparison.html) · [几何推抓](push_comparison.html) · [多物体分拣](clutter_comparison.html) |
| 视觉与触觉 | [RGB-D 抓取](#v07-rgb-d-视觉抓取) · [连续触觉反馈](#v05-搬运时的连续触觉反馈) · [视觉报告](vision_comparison.html) · [触觉报告](sensor_comparison.html) |

HTML 报告可下载后在本地浏览器打开。以下各版本的按键和启动命令适用于各自的实验窗口。

## v0.19 三机械臂抓取对比

原版三台机械臂在已知位姿组各通过 60/60。加入定位误差后，Panda 通过 53/60，PiPER 41/60，UR5e 60/60。该版本与 v0.20 使用不同的测试种子。

```powershell
# 每条命令运行 180 次抓取，覆盖 experiments/arms 下对应的 JSON
.\.venv\Scripts\python.exe robot_bench.py --legacy
.\.venv\Scripts\python.exe robot_bench.py --legacy --noisy
```

## Panda 原版无窗口测试

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 -Headless -Episodes 10
```

第一轮是固定起点，后续按指定种子把起点在 X/Y 各扰动最多 2.5 cm。成功要求有双指接触抬升、夹爪张开释放、方块稳定落在桌面且距离目标中心小于 3.5 cm。方块由接触仿真搬运，没有焊接、绑定或中途改写物体位姿。

- `grasp.py`：位置逆运动学、夹爪控制、动作序列与评估。
- `model/workcell.xml`：桌面、方块和投放区。
- `model/panda.xml` 与素材：Google DeepMind MuJoCo Menagerie 的 Franka Emika Panda；来源提交见 `model/UPSTREAM_COMMIT`，许可证见 `model/LICENSE`。

## 精细操作实验台 v0.2 / v0.3

使用 `run.ps1 -Classic` 可启动 v0.1。新实验台共用项目 .venv 和原有依赖，在项目目录运行以下任一命令。

```powershell
.\.venv\Scripts\python.exe lab.py
.\.venv\Scripts\python.exe lab.py --task adaptive --hard --seed 123
```

按 G 开始，结束后再次按 G 自动抽取下一个样本。R 中断并重抽，数字键立即切换任务，鼠标左键拖动视角，滚轮缩放，Esc 退出。窗口显示双指法向力、开度和全程峰值。曲线每 20 ms 采样，破损判定和峰值统计每 2 ms 更新。

| 键 | 任务 | 实验内容 |
|---|---|---|
| 1 | cube | 普通方块，起点 X/Y 各随机 ±2 cm |
| 2 | rotate | 长方体初始偏航 −40° 至 −10°，空中俯仰 15°、横滚 18°，最终水平放入偏航 30° 的浅槽。要求实际倾角超过 12°，落点误差小于 10 mm，三维角误差小于 6° |
| 3 | fragile | 粉色刚体，逐步闭合并根据受力较大一指的法向力调节夹爪。默认目标 0.55 N，任一指超过 0.85 N 即变红并判失败。用 --force 0.05 或 --force 0.98 观察失败 |
| 4 | adaptive | 质量、摩擦和起点随机，试提后由监督学习模型决定是否加力。--hard 只影响此任务 |

![自适应抓取与接触力曲线](lab-preview.png)

### 学习任务和复现

物体质量 35–130 g，滑动摩擦系数 1.05–1.50。困难组取 105–130 g 和 1.05–1.20。先用 0.55 N 指令试提 4 mm，记录手腕和物体之间竖直距离的变化。输入来自仿真位姿，模型看不到质量和摩擦参数。训练标签为维持低力时整轮是否失败。枚举相邻样本的滑移中点，选分类错误最少的阈值。随附模型在 64 个样本上有 9 次低力失败，分类误差 4/64。试提滑移超过约 2.575 mm 时提高至 0.73 N，否则保持 0.55 N。两档力度由人工指定，轨迹和底层控制仍由规则生成。

```powershell
# 重新训练会覆盖项目内的 slip_tree.json
.\.venv\Scripts\python.exe lab.py --train --episodes 64 --seed 2026
# 三种策略按相同顺序重放同一批随机参数，每组独立计分
.\.venv\Scripts\python.exe lab.py --compare --episodes 30 --seed 42
.\.venv\Scripts\python.exe lab.py --compare --hard --episodes 12 --seed 123
# 单任务回归，任务名可换成上表中的英文名
.\.venv\Scripts\python.exe lab.py --headless --task rotate --episodes 10
.\.venv\Scripts\python.exe -m unittest -v test_lab
# 隐藏 GLFW 窗口，调用按键回调并实际渲染四个任务，需要 OpenGL
.\.venv\Scripts\python.exe lab.py --smoke
```

| 本机测试 | 固定 0.55 N | 试提后统一 0.73 N | 学习策略 |
|---|---:|---:|---:|
| 普通组成功 | 29/30 | 30/30 | 30/30 |
| 普通组平均单指峰值 | 0.634 N | 0.757 N | 0.602 N |
| 困难组成功 | 0/12 | 11/12 | 11/12 |
| 困难组平均单指峰值 | 1.360 N | 0.783 N | 0.783 N |

目标力不等于实际峰值，滑动和碰撞也可能造成超限。困难组全部触发加力，第 2 个样本在抬升时达到 0.853 N，虽然落点误差只有 1.87 mm，仍记为破损。小样本结果仅适用于上述仿真条件。破损由阈值标记，不模拟材料断裂或弹性变形。初始物体平放，抓取位姿来自场景参数，尚未加入视觉估计。

## 未知材质抓取实验

在项目目录执行。只需原有 .venv 中的 NumPy 和 MuJoCo 等依赖，训练与对比都不创建窗口。

```powershell
# 使用已训练模型，运行 5 次无窗口抓取
.\.venv\Scripts\python.exe material_lab.py --headless --policy ppo --episodes 5
# 查看同一物体，按 1–4 切换控制器，再按 G
.\.venv\Scripts\python.exe material_lab.py --seed 21000
# 重新训练，会覆盖 elastic_ppo.npz 和 ppo_training.json
.\.venv\Scripts\python.exe train_ppo.py --seed 17000 --updates 24 --batch 16
# 每组 24 个物体，共 192 次评测，更新 elastic_results.json 和 comparison.html
.\.venv\Scripts\python.exe material_lab.py --compare --episodes 24 --seed 21000
# 单元测试与隐藏渲染检查
.\.venv\Scripts\python.exe -m unittest -v test_lab test_elastic
.\.venv\Scripts\python.exe material_lab.py --smoke
```

打开 [本机对比报告](comparison.html) 可切换测试组和样本。命令行参数 --hard 选择困难组，--compare 总是评测两组。3D 窗口中 G 重播当前样本，N 换下一个，R 中止并重置。数字键切换策略后沿用同一物体。左键拖动旋转视角，滚轮缩放。原实验台仍由 lab.py 启动。

| 键 | --policy | 试提后的目标力 |
|---|---|---|
| 1 | fixed | 始终 0.55 N |
| 2 | high | 始终 0.73 N |
| 3 | tree | 加载原有 slip_tree.json，依据试提滑移选择 0.55 或 0.73 N |
| 4 | ppo | 试提后、开始抬升和抬升 0.3 秒时各输出一次连续目标力，最后一次保持至释放 |

### 物理模型与评分

elastic.py 在原工作台上生成 40 mm 宽的夹心块。22 mm 刚性内芯的两侧各有一块 9 mm 厚的接触面，每侧通过独立的滑动关节、线性弹簧和阻尼器向内压缩，单侧最大行程 6 mm。两侧位移之和为压缩量。弹性沿夹取方向生效，未建模任意方向的弯曲、撕裂或断裂。

单侧刚度在 150–480 N/m 之间随机采样，普通组总质量 35–130 g、摩擦系数 1.05–1.50，困难组总质量 105–130 g、摩擦系数 1.05–1.20。起点各轴随机 ±2 cm。所有控制器先用 0.55 N 试提 4 mm，再由控制策略给出目标力。底层每 2 ms 根据较大单指法向力调整夹爪指令。

任一指超过 0.85 N 或总压缩超过 8 mm 记损伤。抬升、搬运中相对闭合时向下滑移超过 12 mm 记滑脱。出现这些情况提前结束，失败样本的最终位置和残余形变为中止时刻读数。成功需要双指抬升、峰值高度超过 12 cm、张开释放、落点误差小于 35 mm、高度误差小于 5 mm、平移速度低于 0.03 m/s，且残余压缩小于 0.3 mm。

### 训练和评测方法

train_ppo.py 用 NumPy 实现 PPO。策略网络和价值网络各有一个 12 单元 tanh 隐层。输入是试提滑移、当前压缩、较大单指力、相对试提后的新增滑移和动作阶段。滑移与压缩直接来自仿真状态，尚未引入传感噪声。训练采用高斯探索，经 tanh 映射至 0.39–0.79 N，测试采用确定性输出。动作在真实的 MuJoCo 仿真回合中执行，机械臂路径仍由逆运动学和规则生成。

成功获得 2 分，失败扣 2 分。各次目标力按范围线性扣 0–0.1 分，最大压缩量按 8 mm 归一并最多扣 0.25 分。使用 GAE，折扣因子 0.99，λ 为 0.95，PPO 比率裁剪范围 0.8–1.2。每次更新对同一批数据最多优化策略 6 次，近似 KL 超过 0.035 即停止本批策略更新。价值网络每批更新 8 次。

默认训练使用种子 17000–17047 的 48 个物体，普通和困难各半。缓存共同的试提状态，每次更新抽取 16 个样本并用当前策略重新执行后续物理过程。384 个训练回合会重复使用这些物体。默认测试使用独立种子 21000–21023 和 21024–21047，四种策略共享每个物体的试提快照。已有决策树沿用刚体任务权重，PPO 针对弹性任务训练，两者输入和决策次数也不同。结果只比较完整控制方案，不能据此推断算法普遍优劣。

## v0.5 搬运时的连续触觉反馈

在 [离线对比报告](carry_comparison.html) 中查看原 PPO 和反馈 PPO 在同一物体上的曲线。下载后用浏览器打开 HTML 即可。每个样本都有重播命令。运行训练和评测无需打开窗口。

```powershell
# 打开 3D 实验。按 1 选原 PPO，2 选反馈 PPO，G 重播，N 换样本
.\.venv\Scripts\python.exe carry_lab.py --scene both --seed 41001
# 单次无窗口重播。偶数测试种子使用 --hard，奇数使用普通组
.\.venv\Scripts\python.exe carry_lab.py --headless --policy feedback --scene both --hard --seed 41000
# 训练会更新 tactile_ppo.npz 和 tactile_training.json，保留 elastic_ppo.npz
.\.venv\Scripts\python.exe train_tactile.py --seed 31000 --epochs 20 --batch 12
# 重建 carry_results.json 和 carry_comparison.html
.\.venv\Scripts\python.exe carry_lab.py --compare --episodes 32 --seed 41000
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe carry_lab.py --smoke --seed 41001
```

### 四种工况

- quiet 让配重保持居中，未施加外力。
- pulse 在搬运开始后 0.55–0.96 秒之间施加一次持续 140 ms 的冲击。向下力为 0.22–0.55 N，横向力为其 45%，左右随机。
- shift 在搬运开始后 0.18–0.48 秒之间，开始将内部滑块的弹簧平衡点向左或向右移动 13 mm，历时 200 ms。配重占总质量 30%，从内芯质量中扣除。顶部红点标记配重位置。图中重心偏移是配重位移乘以质量占比，沿物体局部 X 轴计算。
- both 叠加外力和配重移动。不同工况共用相同的弹性物体和可移动配重结构。

### 策略和评测范围

抓取、试提和抬升均使用冻结的 elastic_ppo.npz。原 PPO 保持最后一次目标力。反馈 PPO 在 1.5 秒搬运期间每 50 ms 根据切向与法向接触力比、左右指力差、压缩量、相邻采样间的相对竖向位移和原目标力重新决策。修正量限制为 ±0.115 N，最终指令限制为 0.39–0.79 N。放置时保持最后一档指令，底层力控仍以 500 Hz 工作。感知来自仿真真值，未加入传感器噪声、延迟或真实触觉阵列。策略不可见扰动时间、配重、质量、刚度或摩擦系数。

训练从 36 个物体中选出进入搬运阶段的 35 个，复用搬运起点并随机切换工况。PPO 采用高斯探索、裁剪目标和 GAE，成功奖励 2 分，失败扣 2 分，另按滑移、压缩、过力和目标力设置逐步惩罚。原有 0.85 N、8 mm、12 mm 终止条件保持不变。

测试种子 41000–41031，每隔一个样本使用困难材质。每个样本和工况都从相同的搬运前状态分别运行两套控制器，前段失败也计入总数。32 个物体重复用于四组工况，共 256 次评测。轨迹记录间隔 50 ms，最后一步可因提前终止而缩短。滑移曲线以试提后为参考，12 mm 的终止条件以闭合后为参考。

| 32 个物体的整轮成功次数 | 原 PPO | 反馈 PPO |
|---|---:|---:|
| 无扰动 | 28 | 27 |
| 仅突发外力 | 15 | 22 |
| 仅配重移动 | 26 | 27 |
| 叠加扰动 | 17 | 20 |

每组都有两个样本在搬运前失败。无扰动时新策略多一次损伤，保留原策略供对照。试运行 `.\.venv\Scripts\python.exe carry_lab.py --scene both --seed 41005`，可重播原 PPO 滑脱、反馈 PPO 完成搬运的案例。

## v0.6 触觉噪声与延迟

在 v0.5 的搬运实验上比较三种策略。原始权重 tactile_ppo.npz 保持不变。默认使用外力冲击和重心移动叠加的 both 场景。

```powershell
# 3D 重播。按 1 选择原反馈 PPO，2 选择原 PPO 加滤波，3 选择鲁棒 PPO，G 重播
.\.venv\Scripts\python.exe sensor_lab.py --profile mixed --seed 62001
# 无窗口单次实验。可选择 feedback、filtered 或 robust
.\.venv\Scripts\python.exe sensor_lab.py --headless --policy robust --profile stress --seed 62000 --hard
# 在原反馈 PPO 基础上继续训练，更新 robust_ppo.npz 和 robust_training.json
.\.venv\Scripts\python.exe train_robust.py --seed 52000 --epochs 16 --batch 12
# 三种策略 × 五种传感器配置 × 32 个物体，更新 sensor_results.json 和 sensor_comparison.html
.\.venv\Scripts\python.exe sensor_lab.py --compare --seed 62000 --episodes 32
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe sensor_lab.py --smoke --seed 62001
```

### 信号处理

只修改搬运阶段 20 Hz 反馈策略读取的观测。左右指法向力、切向力总量、压缩量、手腕与物体的竖向距离分别加入独立的逐帧高斯噪声。标准倍率下标准差为 0.055 N、0.055 N、0.09 N、0.28 mm、0.20 mm。各通道还有回合内固定的零偏，零偏标准差为对应噪声的 40%。力和压缩量读数下限为零。参数为仿真实验设定，未经实物标定。

传感器队列在搬运开始时清空，每帧 50 ms。收到首包前将四个标准化触觉特征置零，仅保留已知的初始目标力特征。滑移增量由相邻送达的距离读数计算。滤波版本在数据送达后采用指数平滑，首包直接使用，之后当前读数占 45%，上一次平滑值占 55%。原反馈 PPO 和滤波对照使用相同权重。新策略和滤波对照使用相同滤波器。500 Hz 底层力控、搬运前的共同轨迹、终止条件及损伤评估继续使用仿真真值。

### 训练与配对评测

训练种子 52000–52047 中有 44 个样本到达搬运阶段。每轮随机选择 0–3 帧延迟，15% 概率关闭噪声，其余情况在 0.3–1.8 倍之间均匀采样。训练覆盖无扰动、外力、配重移动和叠加扰动。策略从原权重初始化，价值网络重新初始化。每次更新采样 12 个回合，共 16 次更新，奖励考虑任务成败、过力、压缩、滑移和目标力变化。

测试种子 62000–62031，偶数为重物低摩擦组，奇数为普通组。每个样本的起始状态、外力、配重运动及误差随机种子在策略间共享。闭环动作会改变实际接触力，因此误差序列相同不代表最终读数相同。每个物体重复用于五种配置，未进入搬运的失败也计入总数。stress 的噪声幅度超出训练范围。结果只反映这一批仿真物体和误差假设。

### 本机评测结果

| 触觉工况 | 噪声倍率 | 延迟 | 原反馈 PPO | 原权重加滤波 | 鲁棒 PPO |
|---|---:|---:|---:|---:|---:|
| clean | 0 | 0 ms | 22/32 | 22/32 | 23/32 |
| noise | 1 | 0 ms | 22/32 | 22/32 | 23/32 |
| delay | 0 | 100 ms | 22/32 | 22/32 | 23/32 |
| mixed | 1 | 100 ms | 20/32 | 21/32 | 23/32 |
| stress | 2 | 150 ms | 20/32 | 21/32 | 23/32 |
| 五组都成功的物体数 | | | 19/32 | 21/32 | 23/32 |

4 个物体在搬运前失败。mixed 中有 4 个物体从原策略失败变为新策略成功，1 个反向变化。用 --profile mixed --hard --seed 62016 可观察峰值指力从 0.900 N 降至 0.799 N，改用 --seed 62018 可观察新策略因压缩量达 8.0003 mm 而失败。样本有限，结论不能直接外推到实机。

[先导实验](pilot/README.md) 在另一组物体上未取得提升。正式训练在原策略输出层偏置上加 0.72 作为初始化，增加滑移惩罚并降低学习率。测试的是整套策略与滤波方案，不能把全部差异归因于某一项改动。

## v0.7 RGB-D 视觉抓取

固定俯视相机在机械臂运动前拍摄一次，估计单个平放物体的中心 XY、顶面高度、平面偏航角和类别。三种物体均有 40 mm 的宽度和高度，两侧有青色弹性接触面。方块长 40 mm，长方块和圆头块均长 96 mm。圆头块两端用圆柱碰撞几何构造。仿真复用 v0.6 的触觉权重与混合误差配置，不用重新训练 PPO。

```powershell
# 重播相机偏移导致滑脱的样本
.\.venv\Scripts\python.exe vision_lab.py --shape cube --seed 81006 --hard
# 后台单次抓取，支持 truth、rgbd 和 shifted
.\.venv\Scripts\python.exe vision_lab.py --headless --shape round --seed 81037 --mode rgbd
# 重新渲染训练集并拟合形状分类器，覆盖 shape_rgbd.npz
.\.venv\Scripts\python.exe vision_env.py --seed 71000 --samples 100
# 后台评测三个组，重新生成 vision_results.json 和 vision_comparison.html
.\.venv\Scripts\python.exe vision_lab.py --compare --seed 81000 --per-shape 16
.\.venv\Scripts\python.exe vision_lab.py --smoke --seed 81001 --shape round
.\.venv\Scripts\python.exe -m unittest -v
```

窗口内按 1、2、3 分别选真值、正常 RGB-D 和相机偏移，G 执行或重播，R 重置，N 换同类物体的新样本。右下角显示抓取前的 RGB 与深度图。--shape cube、bar、round 选择生成哪类测试物体，视觉推理只接收图像和分类器权重。--hard 生成较重、低摩擦的物体。无窗口渲染仍需 OpenGL 支持。

### 感知与控制

- 相机位于桌面上方 390 mm，垂直视场角 40°，图像分辨率 384 × 320。亮度倍率在 0.82–1.12 之间随机变化，RGB 加入标准差为 3 个灰度级的噪声，深度加入标准差为 0.7 mm 的噪声和 1.5% 随机缺测。
- rgbd.py 利用已知桌面高度分离前景，验证青色接触面，再把有效深度像素反投影到工作台坐标系。用训练集的 300 帧图像拟合六维几何特征上的多类逻辑回归，位置与朝向由几何算法求解。方块用四阶矩确定边缘方向，再按接触面颜色消除 90° 歧义。其余物体按轮廓主轴定向。夹爪朝向按 180° 对称计算误差。
- 预测中心、顶面和角度决定下探点及手腕旋转，类别选择定向方法和接近时长。视觉未检出时评测记失败，不改用真值。三组共用相同的腕部静态补偿、目标区、扰动、传感误差序列和触觉策略。20 Hz 触觉反馈包含噪声和 100 ms 延迟，搬运叠加重心移动和外力冲击。
- 比较范围是抓取前的定位和形状信息。接触力、滑移和形变仍从仿真状态生成，底层力控和评分仍使用 MuJoCo 数据。当前仅验证单物体、已知桌面和三类外形，没有任意六自由度、遮挡堆叠或实机验证。

### 配对结果

每类 16 个独立样本，种子 81000–81047，每类一半为困难材质。每个样本分别从相同初始物理状态执行三次。偏移组相机 X、Y 方向分别移动 +1、−1 mm，并绕竖轴转 1°，推理仍使用原标定。

| 输入 | 分类正确 | 平均平面误差 | 平均偏航误差 | 成功 | 损伤 | 滑脱 |
|---|---:|---:|---:|---:|---:|---:|
| 仿真真值 | 已知 | 0 | 0 | 24/48 | 22 | 2 |
| RGB-D | 48/48 | 0.073 mm | 0.064° | 25/48 | 21 | 2 |
| RGB-D 安装偏移 | 48/48 | 1.504 mm | 1.017° | 23/48 | 16 | 9 |

正常 RGB-D 顶面高度平均绝对误差为 0.011 mm。相机理想标定、固定物体高度和大量像素的聚合使本实验精度较高，这些数字不能外推到实物。正常视觉与真值组有 45 个样本结果一致，81037 和 81043 由损伤变为成功，81014 由成功变为损伤。单次净增 1 个成功样本不足以说明视觉优于真值。正常视觉组的普通物体成功 20/24，困难物体成功 5/24。仅改进初始感知无法解决全部抓取失败。

## v0.13 自适应探索与日常物品

在项目目录选一条运行，按 **G** 开始。**3 / 4 / 5 / 6 / 7** 分别选择几何推抓、联合 PPO、风险 PPO、固定主动触觉和自适应探索。左键旋转、右键平移、滚轮缩放，**V** 俯视，**C** 复位。加 `--headless` 在后台执行。

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --order adaptive --seed 97010
.\.venv\Scripts\python.exe clutter_lab.py --order adaptive --household mug --seed 96071
.\.venv\Scripts\python.exe clutter_lab.py --order adaptive --household bottle --seed 96071
```

### 探索策略

冻结风险 PPO 的目标选择、推拨和试提控制，新增两阶段拟合 Q 学习。第一阶段根据相机估计形状、角度、夹爪间隙、抓取偏移和风险预测选择跳过、0.24 N 或 0.32 N。第二阶段加入首次触觉读数，选择停止或换档再测一次。首轮 2.06 秒，第二轮复用接近动作，增加 1.16 秒。两轮均完成时采用较保守的夹力上限。跳过探索仍有原来的 4 mm 试提。

训练种子 86000–86023。每桌固定首次抓取目标，重置到相同起点，分别执行五种方案，共 120 次物理抓取。收益考虑成功、损伤、邻物接触、峰值力、探索时间和风险预测误差的变化。训练集回放比较 8 个时间成本，先最小化损伤，再最大化成功数，最后选耗时最短的方案。训练布局较少，预测器沿用固定 0.32 N 的触觉模型，低压读数属于迁移使用。

### 五策略对照

12 桌连续布局和 8 桌定向回归合并统计。复用已核对的 80 次历史基线，另跑 20 桌自适应策略。初版在这些布局上复测过多，随后改用训练集回放选时间成本，因此本组只作回归比较。

| 策略 | 入位 | 清台 | 抓取损伤 | 推拨损伤 | 平均仿真秒 |
|---|---:|---:|---:|---:|---:|
| 几何规划 | 48/60 | 11/20 | 6/54 | 1/12 | 41.30 |
| 联合 PPO | 46/60 | 10/20 | 7/53 | 1/14 | 41.61 |
| 风险 PPO | 45/60 | 11/20 | 6/51 | 3/18 | 42.40 |
| 固定主动触觉 | 46/60 | 11/20 | 6/52 | 1/16 | 47.85 |
| 自适应探索 | 46/60 | 12/20 | 5/51 | 3/18 | 43.49 |

自适应策略跳过 44 次、单轮 1 次、两轮 6 次。首轮均为 0.32 N，复测均为 0.24 N。探索总耗时从 107.12 秒降至 21.38 秒，平均每桌省 4.36 秒。抓取损伤减少一次，但推拨损伤增加两次，整桌总损伤未降低。自适应模式保留为可选实验。

### 日常物品独立演示

![弹力球、鸡蛋、马克杯](household_mug.png)
![弹力球、鸡蛋、矿泉水瓶](household_bottle.png)

每桌三件小比例仿真物品。弹力球用弹簧外壳模拟双指方向的压缩，椭球形鸡蛋用 0.78 N 单指峰值判损，瓶子有瓶颈和瓶盖，马克杯有分段杯壁、开口和环形把手。没有模拟蛋壳裂纹、连续软体或液体流动。每个工位的类别和朝向已知，深度图估计位置。新物品不参与推拨或原三类视觉分类器训练，原风险网络没有专门学习这些类别。两种组合各测试 96071、96072，4 桌 12 件均入位，策略均跳过额外探索。该结果单列，不计入五策略对照。

[配对样本](exploration_samples.json) · [训练回放](exploration_training.json) · [权重](exploration.npz) · [五策略明细](adaptive_results.json) · [日常物品明细](household_results.json)

按顺序重新采集、训练、复跑全部五策略和日常物品演示。已有权重时可跳过前两条。

```powershell
.\.venv\Scripts\python.exe collect_exploration.py
.\.venv\Scripts\python.exe train_exploration.py
.\.venv\Scripts\python.exe joint_report.py --adaptive
.\.venv\Scripts\python.exe household_lab.py
```

## v0.12 主动触觉探索

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --order active --seed 96071
```

按 **G** 运行，**3 / 4 / 5 / 6** 依次切换几何规划、联合 PPO、风险 PPO 和主动触觉。加 `--headless` 可在后台执行。主动触觉沿用 v0.11 的选物与推拨策略，增加正式闭合前的接触测量。抓取期间界面显示估计刚度、损伤风险和夹力目标上限。

### 探索与夹力控制

1. 到达抓取位置后，夹爪以 0.14 N 轻触、0.32 N 微压，维持微压沿原试提路径上移约 0.8 mm，再降回原位并卸压至 0.16 N。整个过程耗时 2.06 仿真秒。允许一侧先接触。探索中单指超过 0.50 N、总压缩超过 4.5 mm、碰到邻物或阶段末未检测到接触时撤回并重拍。
2. 每阶段对末尾 25 个物理步的法向力、压缩量和切向力取均值。从力与压缩量的变化估计刚度，用小型网络估计质量、摩擦系数。探索读取仿真接触量，没有额外注入噪声或延迟。推理不读取材质标签。
3. 正则化逻辑回归结合触觉特征、形状和接触前的损伤概率输出新预测。根据估计刚度和新风险设定 0.50–0.76 N 的夹力目标上限，持续到搬运结束。目标上限不保证瞬时力峰值，仍使用原来的 0.85 N / 8 mm 损伤判据。保留原有 4 mm 试提与带噪声、延迟的搬运触觉反馈。

### 复现

已附 [探索样本](active_samples.json)、[训练摘要](touch_training.json)、[模型](active_touch.npz) 和 [评测明细](active_results.json)。以下命令分别重新采集样本、训练、运行全部四种策略，均在项目目录执行。

```powershell
.\.venv\Scripts\python.exe collect_touch.py
.\.venv\Scripts\python.exe train_touch.py
.\.venv\Scripts\python.exe joint_report.py --active
```

训练用 85000–85035 共 36 桌，在冻结的风险 PPO 上执行探索，采集 89 次抓取，其中 12 次损伤。按布局分六折选择正则强度。测试沿用 12 个连续布局和 8 个定向回归布局。本次复用已核对的 60 次基线运行，主动策略独立执行 20 桌。预测比较仅使用完成探索的同一批抓取，两次预测与相同的最终损伤标签比对；整桌统计另外包含推拨和探索中止。几何规划与联合 PPO 没有损伤概率输出。

### 四策略实测

| 策略 | 连续布局入位 | 定向回归入位 | 清台 | 损伤动作 | 平均仿真秒 |
|---|---:|---:|---:|---:|---:|
| 几何规划 | 30/36 | 18/24 | 11/20 | 7 | 41.30 |
| 联合 PPO | 28/36 | 18/24 | 10/20 | 8 | 41.61 |
| 风险 PPO | 28/36 | 17/24 | 11/20 | 9 | 42.40 |
| 主动触觉 | 27/36 | 19/24 | 11/20 | 7 | 47.85 |

52 次探索均完成，探索阶段无损伤。正式闭合前的质量、摩擦系数和刚度平均绝对误差分别为 8.0 g、0.098 和 1.24 N/m。相对风险 PPO，主动触觉多入位 1 件、少 2 次损伤，每桌多用 5.45 仿真秒。几何规划在这组布局上仍然入位最多。四种策略均未接触邻物。

| 同一批 52 次抓取 | 损伤 Brier 分数 ↓ | ROC AUC ↑ | 分类正确 | 检出损伤 | 误报 |
|---|---:|---:|---:|---:|---:|
| 接触前 | 0.1306 | 0.478 | 44/52 | 0/6 | 2 |
| 微压试载后 | 0.0778 | 0.761 | 47/52 | 1/6 | 0 |

按 50% 阈值分类仍漏报 5 次损伤，不能把低概率视作安全保证。实际控制连续调整夹力上限，不使用该分类阈值。另有 1 次推拨损伤，故整桌合计 7 次。对照样本小，结果只反映这些布局和仿真传感器条件。

## v0.11 材质与损伤风险

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --order risk --seed 96071
```

多物体演示中按 **G** 开始，**3 / 4 / 5** 分别切换几何推抓、联合 PPO、风险 PPO，**N** 换布局。切换策略会重置场景。左键拖动旋转、右键拖动平移、滚轮缩放，**V** 俯视，**C** 恢复默认视角。播放中也可以调整视角，不改变 RGB-D 传感器或仿真状态。命令加 `--headless` 可无窗口执行。

### 两阶段决策

1. 规划时没有接触信息。模型根据形状、朝向、抓取偏移或推拨轴向和距离，预测成功、损伤、其他结果三类概率和耗时。推拨成功沿用接触且移动超过 3 mm 的定义。风险策略使用 v0.10 联合 PPO 的分数，加上约 `2.705 × 成功概率 − 3.060 × 损伤概率 − 0.015 × 预计秒数`，在原有安全约束内选动作。
2. 抓取试提 4 mm 后，材质网络用滑移、压缩和双指受力估计质量、摩擦系数与弹性面刚度。此时使用现有试提控制器的理想仿真读数。风险网络将估计值纳入预测，在 −0.055、0、+0.025 N 三种夹力修正中选择，额外扣除修正绝对值的两倍。调整与抬升期间目标限制在 0.39–0.79 N，搬运继续使用带噪声和延迟的触觉 PPO。未进入试提的动作没有材质估计。

### 复现实验

下列命令分别采集探索样本、训练和运行三策略对照。仓库已包含 [样本](risk_samples.json)、[训练记录](risk_training.json)、[权重](risk_ppo.npz) 和 [对照明细](risk_results.json)，可以跳过已有步骤。

```powershell
.\.venv\Scripts\python.exe collect_risk.py
.\.venv\Scripts\python.exe train_risk.py
.\.venv\Scripts\python.exe joint_report.py --risk
```

探索使用独立布局 84000–84035，共 119 个动作、85 次试提。两个单隐层网络分别学习材质回归、结果分类和耗时回归。仿真材质标签只用于训练和评价。原联合 PPO 冻结，新增的三个系数用 202 组候选动作做单步模型式 PPO 更新，枚举动作概率并裁剪概率比，保留最低成本权重。训练曲线记录模型预测收益，实际效果看独立的 MuJoCo 测试。此前两组基线复用 v0.10 已保存的 40 次运行，复现命令会重跑所有策略。

### 三策略实测

| 策略 | 12 桌连续布局入位 | 8 桌定向回归入位 | 总清台 | 损伤动作 | 平均仿真秒 |
|---|---:|---:|---:|---:|---:|
| 几何规划 | 30/36 | 18/24 | 11/20 | 7 | 41.30 |
| 联合 PPO | 28/36 | 18/24 | 10/20 | 8 | 41.61 |
| 风险 PPO | 28/36 | 17/24 | 11/20 | 9 | 42.40 |

风险 PPO 有 4 次在仍有抓位时先推拨。96014 中先推圆头物体后清台，96009 中首次抓取和后续推拨各发生一次损伤，未能入位。三种策略都没有邻物接触。样本较小，风险 PPO 尚未减少损伤，保留为可选实验模式。

51 次试提后，质量、摩擦系数、刚度的平均绝对误差分别为 15.5 g、0.092、6.6 N/m，直接取参数范围中点分别为 22.1 g、0.091、73.5 N/m。摩擦估计未超过中点基准。69 次实际动作的最终损伤预测 Brier 分数为 0.099，耗时平均绝对误差 1.49 秒。预测仅供仿真策略选择，不能代替接触保护。

## v0.10 推抓联合 PPO

在项目目录运行。第一条使用已训练权重无窗口执行，去掉 `--headless` 可打开演示窗口。按 **4** 选择联合 PPO，按 **3** 切换几何推抓，按 **G** 运行。第二条重跑对照实验，第三条从零训练并覆盖联合策略权重及训练记录。

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --order joint --seed 96071 --headless
.\.venv\Scripts\python.exe joint_report.py
.\.venv\Scripts\python.exe train_joint.py
```

### 策略如何决策

高层根据 RGB-D 识别结果、重试记录和几何预测，在同一次决策中比较抓取与推拨。动作包含抓取目标和夹爪偏移，或推拨目标、局部轴向及 20–100 mm 的距离（步长 10 mm）。推拨可以早于第一次抓取，也允许第一推暂时没有解锁抓位。几何模块继续排除扫掠碰撞、越界和超预算的动作。每次执行后重新观察，每桌最多两推。只要有候选就会选择一个动作，尚未学习主动结束。

[策略](joint_policy.py) 对每个动作使用共享的 16 维线性打分，特征含抓位净增量、形状、推距、边界距离、夹爪间隙和重试历史。训练按 softmax 概率采样，评测取最高分。报告中的概率表示选择倾向，不代表成功率。执行器、限力、RGB-D 模型和底层触觉 PPO 与 v0.9 共用。可用 `--seed 98083` 查看提前推拨的例子，模型在仍有抓位时先尝试推长方块 30 mm，触发限力后改抓圆头物体。此布局按行为筛选，未计入对照。

### 训练与评测

[训练脚本](train_joint.py) 从零权重开始，用离散 PPO 裁剪目标（0.2）、折扣回报（0.96）和按可选抓位数量及是否可推分组的价值基线更新。第一阶段从 81000–81159 抽取 1,536 桌，使用平面位移和随机失败近似，累计 6,115 步。第二阶段用 82000–82011 和 12 个 83xxx 受阻布局，在 MuJoCo 中实际执行 81 步。微调奖励为入位 +1、损伤 −0.6、邻物接触 −0.8、其余失败 −0.22，推移本身 0，每仿真秒扣 0.012，清台额外 +0.5。训练只更新高层策略。

[训练记录](joint_training.json) · [权重](joint_ppo.npz) · [配对测试明细](joint_results.json)

| 评测集 | 高层策略 | 入位 | 清台 | 推拨次数 | 损伤动作 | 平均仿真秒 |
|---|---|---:|---:|---:|---:|---:|
| 连续布局 97000–97011 | 几何 | 30/36 | 8/12 | 3 | 3 | 35.43 |
| 连续布局 97000–97011 | 联合 PPO | 28/36 | 7/12 | 5 | 4 | 36.16 |
| v0.9 定向回归 | 几何 | 18/24 | 3/8 | 9 | 4 | 50.09 |
| v0.9 定向回归 | 联合 PPO | 18/24 | 3/8 | 9 | 4 | 49.78 |

这 20 桌都未出现邻物接触，两种策略均未在存在抓位时推拨。布局 97006 中，几何策略推圆头物体 50 mm，PPO 推长方块 90 mm，两者均清台。唯一入位数不同的是 97005，几何规划先抓圆头物体并清台，PPO 先抓长方块触发损伤，之后只完成 1 件。97004 中两者推拨圆头物体时均出现损伤，PPO 追加的 20 mm 推拨未带来入位收益。本次样本较小，尚无证据说明新策略总体更优。

## v0.9 主动推拨与抓取联合规划

在项目目录运行以下命令。第一条在后台模拟，第二条打开演示窗口，第三条重新生成 [结果明细](push_results.json) 和 [离线报告](push_comparison.html)。

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --order push --seed 96071 --headless
.\.venv\Scripts\python.exe clutter_lab.py --order push --seed 96071
.\.venv\Scripts\python.exe push_report.py
```

窗口中按 **3** 选择推抓联合规划，**G** 执行，**1** 切回原有间隙规划。默认策略仍为 `plan`。布局 96071 会先搬走方块，再沿长方块的长轴推约 60 mm，重新拍摄后依次抓取剩余两件。

规划器优先直接抓取。当 RGB-D 识别出至少两件物体、有空闲放置位且没有安全抓位时，枚举物体局部两轴的正反方向和 20–100 mm 推距。检查物体和闭合指尖扫过的区域、相机边界，再对位移误差 −6、0、+4 mm 分别预测下一步能抓的目标数，优先选择最差情况下也能解锁更多目标的短推。高层采用几何前瞻，沿用已有视觉模型和稳健触觉 PPO 完成抓取，本版没有训练推拨策略。

Panda 闭合指尖接触物体，随推拨略微上抬。单指接触力超过 0.74 N 或碰到邻物就撤回。这里用仿真接触力直接保护，保留 0.85 N 和 8 mm 的损伤判据，撤回时仍可能出现力峰值。每次推后都重新观测，不重置物体；失败目标不再推，每桌最多推两次。日志中 `pushed` 表示发生接触且沿计划方向移动超过 3 mm，是否解锁要看下一帧的抓位及最终入位结果。

| 8 组配对回归 | 静止入位 | 整桌清空 | 每桌平均仿真时间 |
|---|---:|---:|---:|
| 只抓取 | 6/24 | 1/8 | 14.6 秒 |
| 推拨与抓取 | 18/24 | 3/8 | 50.1 秒 |

定向选取 7 个会受阻的布局和 1 个可直接清台的布局，部分场景用于调试，结果仅描述这组回归。只抓取策略受阻即停。联合策略共尝试 9 次推拨，6 次移开物体并解锁抓位，3 次限力撤回，无推拨损伤或邻物接触。96004 两次均触发限力，仍只入位 1 件。另有 4 桌在首次抓取时出现损伤，两种策略都未能清空这些桌面。

## v0.8 多物体分拣

运行下方第一条命令，按 G。第一次尝试时夹爪保持张开，机械臂撤回后会重新观察，依次搬走方块、长方块和圆头块。去掉 --miss-once 可正常抓取。启动时只需已有的项目 .venv 和已提交的权重。

```powershell
.\.venv\Scripts\python.exe clutter_lab.py --seed 96000 --miss-once
.\.venv\Scripts\python.exe clutter_lab.py --headless --seed 96005
.\.venv\Scripts\python.exe clutter_lab.py --smoke --seed 96000 --miss-once
# 以下命令分别覆盖多物体分类器、配对结果及离线报告
.\.venv\Scripts\python.exe train_clutter.py --seed 91000 --scenes 100
.\.venv\Scripts\python.exe clutter_lab.py --compare --seed 96000 --scenes 8
.\.venv\Scripts\python.exe -m unittest -v
```

窗口中按 1 选择空间排序，2 切换就近优先，F 切换首次空夹，N 换布局，R 重置，Esc 退出。切换策略、故障或布局都会重置整桌，按 G 开始。右下角显示最近一次观察的彩色图和深度图。

### 决策与重规划

- 同一场景放置方块、长方块和圆头块各一件，每件都有独立的自由关节、弹性接触面和移动配重。质量随机取 38–118 g，摩擦系数 1.12–1.50，单侧刚度 180–470 N/m。生成布局时要求外接矩形间隔超过 6 mm，至少一对间隔小于 22 mm，且至少有一个可行起手动作。
- 主相机按深度前景的四连通区域分割物体，用独立训练的逻辑回归分类器和轮廓几何估计类别、中心和偏航角。训练使用种子 91000–91099 的 100 桌图像，三类各 100 个实例。类别作为本桌物体标识。第二台俯视深度相机检查三个投放位是否空闲。
- 抓取顺序由几何规则决定。以有向矩形估计夹指下探和闭合时扫过的区域，排除净空小于 4 mm 的方案。长物体还尝试沿长轴左右偏移 11 mm。空间排序优先移走阻挡其他中心抓位的物体，同时考虑净空、偏心距离和先前失败次数。就近对照以抓取区中心距离为主，使用相同的净空检查。
- 搬运沿用已训练的鲁棒触觉 PPO 和 100 ms 延迟、噪声、外力及配重移动。物体先抬高再横移，张开后撤回观察位。每次尝试后重新拍摄并重新计算候选，场景不回滚，未搬走和受损物体继续参与碰撞。空夹或滑脱后降低原目标优先级，每件最多尝试两次。受损物体停用。没有可行抓位、投放位被占用或无法可靠区分物体时停止。
- 最终统计要求物体已完成双指抬升、释放和回弹，并在整桌结束时仍稳定留在自己的投放位。记录机械臂或当前目标与其他物体的实际接触，以及邻物动作前后的平面位移。几何筛选主要覆盖桌面抓取区，未做任意三维堆叠、同类多实例跟踪、推挤解困或整臂全路径无碰撞证明。

### 本机配对评测

测试种子 96000–96007。每个布局有三次独立重播，初始识别结果匹配。完整记录见 [clutter_results.json](clutter_results.json)，可视化见 [clutter_comparison.html](clutter_comparison.html)。

| 策略 | 最终放稳件数 | 三件全部完成 | 尝试次数 | 发生邻物接触的尝试 |
|---|---:|---:|---:|---:|
| 空间排序 | 14/24 | 2/8 桌 | 20 | 0 |
| 就近优先 | 13/24 | 2/8 桌 | 18 | 0 |
| 空间排序，首次强制空夹 | 11/24 | 1/8 桌 | 27 | 0 |

8 次强制空夹都触发了重新观察和下一次抓取，6 次换了目标，4 次最终放稳了起初漏抓的物体。普通空间排序组有 6 件因损伤失败、4 件未能尝试。两种排序只差一件，不能据此认定空间排序普遍更好。96004 展示了夹爪净空不足时主动停止的情况。未对触觉 PPO 重新训练。

## v0.18 柔顺操作与全流程强化学习

[查看放置与松爪对照实验](experiments/compliant/README.md)。本版本保留 v0.17 刚性附件和原装控制，单独建立可伸缩的柔性指尖模型。依然是单个直立马克杯的仿真任务。

- 触杆和导轨的附加总质量为 1 g。三个带限位的滑动关节分别模拟伸缩、竖向支撑和侧向让位，用受速率限制的弹簧平衡点驱动。它是柔顺机构的近似模型，不模拟材料内部应力。触杆法向力计入左指，超过 0.18 N 时限制上托目标。每指损伤阈值仍为 0.85 N。
- 深度图估计杯耳方向和尺度，径向位置随尺度调整。接近姿态固定为俯仰 10°，实际动作前仍检查碰撞。下降时先减小竖向支撑，再主动缩回触杆。放置高度相对于抓取时的工具中心高度，按所选补偿量截短下降路径。
- 采用分阶段 PPO，在闭合前选伸出量（10、13、16 mm），试提后选支撑位移（6、10、14 mm），搬运后选放置高度补偿（5、8、11 mm），最后选松爪等待时间（0、120、240 ms）。各阶段使用独立线性策略和价值函数，后续观测增加双指力、压缩量、触杆力和位移。底层力伺服和退出顺序由规则执行。阶段决策读取仿真接触信号，搬运增力保留原有带噪声与延迟的触觉总线。
- 48 个训练场景各采样 4 次，共 12 批，每批 16 次新仿真，每批更新 4 次，折扣 0.98，PPO 裁剪范围 0.8 至 1.2。放稳、承重、收杆得到奖励，损伤、滑落、放置或释放损伤、释放峰值力和耗时扣分。提前终止只更新已经执行的决策。完整奖励见 [训练脚本](mug_flex_ppo.py)。

在项目根目录执行。第一条使用已发布权重重跑测试，添加 `--train` 会重新训练并覆盖权重和实验记录。第二条运行额外减压对照与新种子复核。第三条核验逐批动作概率、模型权重和配对关系，再生成报告。

```powershell
.\.venv\Scripts\python.exe mug_flex_ppo.py
.\.venv\Scripts\python.exe mug_relief.py
.\.venv\Scripts\python.exe mug_flex_report.py
.\.venv\Scripts\python.exe -m unittest -q test_mug_flex
```

## v0.17 六自由度抓取与杯耳穿入

[配对结果与承重判定](experiments/threading/README.md) 记录了原装夹爪和带细杆附件两种配置。原装 PPO 和固定排序均放稳 20/24 次，v0.16 自主选择为 19/24 次。附件 PPO 在 24 场都穿入杯耳，7 次最终放稳，尚无同时满足承重和放稳的测试样本。附件仅在独立实验启用，原演示和物理基线不变。

以下命令在项目根目录后台运行，不打开交互窗口。已发布仿真表和模型，直接运行第三条即可重新评估。重新采集、训练或评估会覆盖对应输出。

```powershell
.\.venv\Scripts\python.exe mug_rollouts.py
.\.venv\Scripts\python.exe mug_ppo.py
.\.venv\Scripts\python.exe mug_thread_bench.py
.\.venv\Scripts\python.exe -m unittest -q test_mug_thread
```

## v0.16 多方向抓取与防滑控制

[马克杯配对实验报告](experiments/directional/README.md) 包含逐场景成绩、部位接触判定和控制器对比。24 个测试场景中自动选择放稳 19 次，已知类别旧几何 4 次，深度几何 3 次，原学习姿态 4 次。固定杯身候选也放稳 19 次。杯沿严格成功 13 次，混合夹持 6 次，单独夹把手 0 次。原杯体、摩擦、损伤阈值和扰动保持不变。

- 从单个直立马克杯的俯视深度图估计杯口中心、尺寸和把手朝向。23 个动作组合腕部偏航、俯仰、径向偏移、高度、预开度和目标力。最后 28 mm 沿工具轴接近，放置时补偿抓取点偏移和高度。仅尝试斜向与垂直接近，未实现水平穿入杯耳。
- 在 20 个独立训练场景采集 460 次试验。部位策略用高斯核岭回归估计各动作严格成功、损伤和滑落的分数，按成功分减 0.45 倍损伤分和 0.12 倍滑落分排序。可用 `mug_policy.rank(obs, weights, part)` 限定 `body`、`rim`、`handle`、`bridge`，省略部位则自动选择。只夹把手没有成功训练样本，限定此动作仅用于诊断。
- 新控制器用双指法向力调节开度。搬运中每 50 ms 从有噪声和延迟的触觉总线读取切向负载比与相对位移变化，最多增力 0.075 N。原有 PPO 权重保持冻结，旧控制对照使用原风险控制与 PPO，新控制使用独立力伺服。

在项目根目录运行以下命令复现。第一条会重新采样并拟合，去掉 `--collect` 可直接用已发布的训练数据拟合。第二条运行全部基线、部位和消融实验。

```powershell
.\.venv\Scripts\python.exe mug_policy.py --collect
.\.venv\Scripts\python.exe mug_benchmark.py
.\.venv\Scripts\python.exe mug_report.py
.\.venv\Scripts\python.exe -m unittest -q
```

## 正式训练与部位采样结果

### v0.14 单件桌面抓放

分别用 40 个场景训练、16 个场景校准、40 个场景测试，每种物品各占四分之一。训练时对每桌实际执行 5 个候选，共 200 次。测试表中每类均为 10 次，损伤按动作统计。

| 方法 | 球 | 蛋 | 瓶 | 杯 | 放稳 | 损伤 |
|---|---:|---:|---:|---:|---:|---:|
| v0.13 旧几何适配 | 10 | 10 | 5 | 2 | 27/40 | 13 |
| 已知初始中心及类别，固定方向 | 10 | 10 | 5 | 1 | 26/40 | 14 |
| 深度几何评分 + 自适应探索 | 3 | 0 | 0 | 1 | 4/40 | 32 |
| 学习姿态 + 自适应探索 | 10 | 9 | 5 | 0 | 24/40 | 16 |
| 学习姿态，关闭额外探索 | 10 | 10 | 5 | 0 | 25/40 | 15 |

旧几何采用已知类别、深度分位数定位、固定腕姿与 24 mm 抓取高度，为随机单件位置将三个工位改为一个宽窗口。它不需要从图像推断类别。深度几何和学习姿态共享同一候选集与自适应探索，适合单独比较排序。学习排序独赢 21 桌、独输 1 桌，成功率差值的配对 bootstrap 95% 区间为 +32.5 至 +67.5 个百分点。相比旧几何则独赢 0 桌、独输 3 桌。学习策略选择的高度全部为 21 mm，几何评分有 30 次选择 29 mm。两者的候选集中均无 24 mm。该对照不足以说明高度是差异的唯一原因。

[原模型](experiments/household/household_model.npz) 在 0.94 倍尺寸上识别正确 20/20，1.09 倍全部拒识。使用 [尺寸归一化模型](experiments/household/household_model_scale_robust.npz) 重放相同深度观测后分类正确 40/40，40 个姿态的选点和腕角保持一致。另在独立尺寸 0.87 和 1.12 上分类正确 48/48，独立的 18 个非训练类样本全部拒识。分类重放不增加物理抓放次数。原模型在开集抓取子集上拒识 9/9，继续按无类别候选抓取时学习组放稳 4/9，几何组 3/9。

[训练与校准明细](experiments/household/fit_data.json) · [配对测试](experiments/household/results.json) · [旧几何](experiments/household/legacy.json) · [识别重放](experiments/household/recognition.json) · [开集抓取](experiments/household/open_set_grasp.json)

### v0.15 马克杯采样

49 帧初始 RGB-D 观测对应 386 次抓取尝试。每个目录包含 `frames.npz`、逐次记录 `attempts.jsonl`、简表 `attempts.csv` 和汇总 `summary.json`。按 `scene_id` 连接观测，深度单位 0.1 mm，0 为缺测。标准组的 legacy 场景与 v0.14 杯子测试场景重合。训练时只选 train 或 targeted_train，并按场景隔离，避免同帧候选跨集合。

| 采集组 | 尝试 | 指定部位双指接触 | 指定部位提起 | 指定部位抓放成功 |
|---|---:|---:|---:|---:|
| [标准](experiments/mug/standard) · 杯身 | 78 | 75 | 49 | 37 |
| 标准 · 杯沿 | 78 | 0 | 0 | 0 |
| 标准 · 把手 | 78 | 8 | 0 | 0 |
| [缩口试采](experiments/mug/targeted_pilot) · 杯沿 | 16 | 7 | 0 | 0 |
| 缩口试采 · 把手 | 16 | 16 | 0 | 0 |
| [缩口](experiments/mug/targeted) · 杯沿 | 60 | 21 | 0 | 0 |
| 缩口 · 把手 | 60 | 60 | 0 | 0 |

缩口把手组 60 次均在抬升时滑落。当前数据可用于失败分析，缺少杯沿和把手的严格正例。各组采样预算和控制参数不同，不能用其中任一组的最佳候选直接对比单次几何规划。

另用标准组的 8 个 holdout 布局做 [32 次配对基线运行](experiments/mug/paired.json)。在 risk 和 adaptive 两种触觉模式下，深度几何各放稳 2/8，学习姿态各 1/8。对照同布局的标准真值候选 0，杯身各 1/8，杯沿和把手各 0/8。几何组两次放稳中仅一次满足同一部位的双指提起判据。该组与 v0.14 的 10 个杯子场景分开统计。

## v0.14 日用品深度识别与抓取姿态学习

这个实验不沿用 v0.13 的已知工位类别和朝向。每次桌面仅放一件可见物品，使用俯视深度图估计球、蛋、瓶、杯四类，生成抓取部位、抓取高度和夹爪方向候选，再用 MuJoCo 的实际抓放和损伤结果训练候选评分器。分类、候选与排序都只读深度图。规划结束后才由仿真器绑定所选物体的传感器、损伤阈值和评测指标。

训练、阈值校准和测试使用不同种子与尺寸比例。将姿态学习与原触觉前端分开比较：已知中心与类别/固定方向、几何姿态+原自适应触觉、学习姿态+原自适应触觉、学习姿态+关闭额外触觉探索。第四组仍使用接触反馈和原风险修正，仅关闭抓取前的额外触探。所有方法在相同场景初始条件逐一重放；旧版多物体报告不混入这组对照。评分的 bootstrap 区间是对各场景配对，样本少时不能据此宣称领先。

PowerShell（已有项目虚拟环境）：

```powershell
.\.venv\Scripts\python.exe household_learning.py --train 10 --valid 4 --test 10 --tries 5 --workers 4 --out experiments\household
.\.venv\Scripts\python.exe household_open_set.py experiments\household\household_model.npz --out experiments\household\open_set.json
.\.venv\Scripts\python.exe household_scaling.py experiments\household\fit_data.json --out experiments\household\scaling.json
.\.venv\Scripts\python.exe household_calibration.py experiments\household
.\.venv\Scripts\python.exe household_open_set.py experiments\household\household_model.npz --per-class 3 --grasp --out experiments\household\open_set_grasp.json
.\.venv\Scripts\python.exe -m unittest test_household_learning
```

Linux 无图形桌面可使用 `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。可以调小 `--workers`，改变并行度不会改变数据种子。快速整条链路用 `--train 2 --valid 1 --test 1 --tries 2`，不能当作正式结果。训练仍使用仓库现有的 MuJoCo 依赖，不需深度学习框架或 GPU。

输出包括 `household_model.npz`、可复算的 `fit_data.json`、配对测试 `results.json`，以及独立开集检查的 `open_set.json`。`scaling.json` 在固定留出的训练场景上对比三种训练数据量，只统计实际执行过的候选；它不是正式测试集的抓放成功率。模型可通过 `household_learning.predict_depth(depth, weights)` 调用，返回类别／拒识、三维抓取点与夹持方向。开集检查对从未参与拟合的方块、长条、圆角几何进行拒识统计；“unknown”不是自动命名新类，亦不代表开集抓取成功。当前只测试单件仿真代理物、共享标定的俯视相机、有限的腕部方向；不包含真实相机、堆叠遮挡或可证明的最优抓法。

可选的 `household_calibration.py` 只重拟合类别头，使用尺寸归一的形态特征；它用额外独立尺寸检查拒识和四类分类，不重训抓取评分器。

## v0.15 马克杯部位抓取样本

以 v0.14 为基础，导出杯身、杯沿、把手的独立仿真采样。候选以静止后杯子的真值位姿生成，仅用于采样和标注，不作为视觉模型输入。杯身以两侧夹持为主；杯沿和把手另有缩小预开口的诊断组。输出既记录意图部位，也按仿真碰撞几何和接触高度记录实际双指部位。完整抓放必须满足原物理通过条件；部位正例还要求实际在对应部位双指提起（高于 75 mm 阶段至少三次采样）。普通触觉闭环保留在全部组里。

```powershell
.\.venv\Scripts\python.exe mug_grasp_samples.py --workers 6 --out experiments\mug\standard
.\.venv\Scripts\python.exe mug_grasp_samples.py --targeted --pilot --workers 4 --out experiments\mug\targeted_pilot
.\.venv\Scripts\python.exe mug_grasp_samples.py --targeted --workers 2 --out experiments\mug\targeted
.\.venv\Scripts\python.exe -m unittest test_mug_grasp_samples test_household_learning
```

Linux 无窗口运行继续使用 v0.14 的 EGL 环境变量。试运行可加 `--smoke`。复用原模型、同一仿真损伤判据和抓取控制。试验只覆盖同一杯模型的尺寸、朝向与桌面位置变化，并未验证真实杯或不同设计的杯把。不把碰到杯把或杯沿算作在该部位抓放成功。

使用上面的正式参数生成两组实验文件后，以下命令补跑旧几何、杯子配对基线和识别重放，再检查模型、种子与接触标签并生成离线报告。已下载完整仓库时可仅运行最后一条。

```powershell
.\.venv\Scripts\python.exe household_baselines.py legacy
.\.venv\Scripts\python.exe household_baselines.py mug
.\.venv\Scripts\python.exe household_replay.py
.\.venv\Scripts\python.exe household_report.py
```
