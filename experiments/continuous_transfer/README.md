# v0.21 · 跨机器人连续抓取与 SO-101 少样本适配

沿用 v0.20 的五台机械臂、五种代理物品、场景、损伤阈值和完整放置判据。输入仍为已知物品类别和带模拟误差的目标位姿，不使用 RGB-D 推理。所有结果仅为 MuJoCo 仿真；SO-101 使用仓库自定义 Parallel80 夹爪。

## 学习的动作

1. **接近角**：相对估计偏航 ±20°，同步加入最多 10 mm 的水平预抓取偏移，形成略斜的下探路径。俯仰与横滚仍固定。
2. **抓取高度**：桌面以上 12–30 mm 的连续 TCP 高度。动作通过原 IK 与位置伺服执行，不共享不同维数的关节命令。
3. **实时力度**：学习 0.34–0.58 N 名义力度。夹持、提起和搬运时以 50 Hz 更新，使用指尖法向力软限和速度限制。
4. **防滑调整**：从有效指尖接触读取切向相对速度，滤波得到风险信号。模型学习补力增益（0–0.18 N），实际增量随当下滑移量改变，接触不足时衰减。卸力和变化率限制是规则；信号来自 MuJoCo 接触约束，并不表示真机已有这种传感器。目标力度不是实际接触力上限。

这是**用仿真回报拟合的连续动作价值模型**，不是 PPO。上下文使用类别、估计位姿和低维机械形态参数。每个训练场景实际执行 6 个连续动作，奖励以放置成功为主，同时扣损伤、碰撞、不可达、峰值和落点误差。回报在同一场景内中心化；用 ridge 拟合动作的二次项与上下文交互项。推理通过有界连续优化寻找四个动作，不运行仿真查询。SO-101 适配冻结来源权重、只拟合残差；scratch 是用同一份 SO-101 采样独立拟合的对照。

## 数据划分和对照

| 组别 | 种子 | 场景 / 实际采样 |
|---|---|---:|
| 来源预训练（Panda、PiPER、UR5e、WidowX） | 4200100–4200103 | 80 / 480 |
| SO-101 适配 | 4250100–4250102 | 5 场景 / 30 次或 15 场景 / 90 次；两档嵌套 |
| v0.20 原留出批次 | 4300000–4300011 | 每台机械臂 60 个场景 |
| SO-101 新留出批次 | 4350100–4350111 | 60 个场景 |

旧测试的 v0.20 结果来自仓库已保存的同种子回放，新增测试则用同一仿真环境和 v0.20 权重重跑。SO-101 不参与连续策略来源训练。其余四臂只报告来源臂的场景外泛化，不声称对四臂也做了留一迁移。对照包括 v0.20 各模式、零样本、5 场景、15 场景、同样 90 次采样从头拟合、同一几何及名义力但关掉反馈、以及只关掉防滑补力。5/15 指场景数，不是抓取次数。初始场景和噪声配对，不把两批数据混成一个独立样本集。

- [scores.md](scores.md)：配对结果和按种子分组的 bootstrap。
- source.json / support.json：逐次训练采样；test.json：逐场景评测。
- actors.npz：连续模型权重，不覆盖 v0.20 权重。
- 接触速度定义参考 [MuJoCo 接触 Jacobian](https://mujoco.readthedocs.io/en/latest/computation.html#contact)。

## 结果摘要与下一步

| SO-101 | v0.20 零样本 | v0.21 零样本 | v0.21 适配 5 场景 | v0.21 适配 15 场景 | v0.20 联合训练 |
|---|---:|---:|---:|---:|---:|
| 原留出 | 34/60 | 48/60 | 51/60 | 52/60 | 52/60 |
| 新留出 | 37/60 | 51/60 | 59/60 | 59/60 | 59/60 |

15 场景适配在这两批中追平 v0.20 联合训练，未超过；新留出 5 场景与 15 场景同分。关闭全反馈后，15 场景策略的成功数未变，因此不能把迁移提升归因于防滑。原批次仍有同一姿态扰动下的 IK 失败；下一轮应独立测姿态可达性与有扰动时的防滑表现，并在新场景验证。四台来源臂并非全部进步（例如 WidowX 250S 低于 v0.20 shared）。

附上的 SO-101 水瓶轨迹（4350101）展示连续控制指令实际变化：名义 0.492 N，232 次 50 Hz 更新中最大指令约 0.544 N；这不能单独证明补力是抓取成功的原因。同场景本策略完成放置，而 v0.20 留一模式发生碰撞。见 so101-bottle-trace.json。

## Windows 复现

在仓库根目录、安装 requirements.txt 后运行：

    .\.venv\Scripts\python.exe -m unittest tests.test_robot_bench tests.test_transfer_ppo tests.test_continuous_transfer
    .\.venv\Scripts\python.exe -m robot_grasp.robots.continuous_replay --robot so101 --item bottle --seed 4350101 --mode adapt_15 --trace __pycache__/so101-bottle.json
    .\.venv\Scripts\python.exe -m robot_grasp.robots.continuous_replay --robot so101 --item bottle --seed 4350101 --mode transfer
    .\.venv\Scripts\python.exe -m robot_grasp.robots.robot_view --continuous --robot so101 --item bottle --seed 4350101 --mode adapt_15 --noisy

窗口按 G 运行，P 切换 v0.20 和连续模式。老命令不加 --continuous 时保持原模式。训练和评测可生成到另一路径，不覆盖仓库记录：

    $env:OPENBLAS_NUM_THREADS = 1
    .\.venv\Scripts\python.exe -m robot_grasp.robots.continuous_transfer all --workers 6 --out __pycache__/continuous-run
    .\.venv\Scripts\python.exe -m robot_grasp.robots.continuous_report --out __pycache__/continuous-run

也可分别执行 collect、train、test、ablate。ablate 在已生成的 test.json 中追加仅关闭滑移反馈的控制组。训练不要求 GPU。底层接触行为可能随仿真版本、浮点或平台差异而改变，建议使用项目固定的 MuJoCo 版本。
