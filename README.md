# Panda 桌面机械臂抓取仿真

MuJoCo 仿真项目，包含规则控制、决策树、弹性物体抓取和 PPO 触觉反馈。原版启动脚本仍运行 v0.1 规则控制基线。所有任务都在仿真中完成，不连接真实机械臂。

最新实验见 [v0.7 RGB-D 视觉抓取](#v07-rgb-d-视觉抓取)。将 [视觉抓取报告](vision_comparison.html) 下载到本地，用浏览器查看同一物体的彩色图、深度图、抓取角和三组结果。另有 [触觉噪声实验](#v06-触觉噪声与延迟) 和 [触觉报告](sensor_comparison.html)。

## Windows 启动

将压缩包解压到 `E:\codex-pj`，它自带 `robot-grasp-sim` 文件夹。装好 64 位 Python 3.12 后，在 PowerShell 运行：

```powershell
cd E:\codex-pj\robot-grasp-sim
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

这里的执行策略只用于新开的 PowerShell 进程，不修改系统设置。若不想用启动脚本，也可手动运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe grasp.py
```

首次需联网安装依赖；机械臂素材已打包。打开窗口后按 **G** 开始，完成后继续按 **G** 可重播，关闭窗口退出。

## 无窗口测试

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 -Headless -Episodes 10
```

第一轮是固定起点，后续按指定种子把起点在 X/Y 各扰动最多 2.5 cm。成功要求有双指接触抬升、夹爪张开释放、方块稳定落在桌面且距离目标中心小于 3.5 cm。方块由接触仿真搬运，没有焊接、绑定或中途改写物体位姿。

- `grasp.py`：位置逆运动学、夹爪控制、动作序列与评估。
- `model/workcell.xml`：桌面、方块和投放区。
- `model/panda.xml` 与素材：Google DeepMind MuJoCo Menagerie 的 Franka Emika Panda；来源提交见 `model/UPSTREAM_COMMIT`，许可证见 `model/LICENSE`。

## 精细操作实验台 v0.2 / v0.3

原来的 run.ps1 和 grasp.py 仍启动 v0.1。新实验台共用项目 .venv 和原有依赖，在项目目录运行以下任一命令。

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
