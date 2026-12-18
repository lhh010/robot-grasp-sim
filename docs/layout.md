# 项目目录与命令迁移

[项目首页](../README.md) · [历史实验手册](experiments.md) · [跨平台复现](../experiments/REPRODUCIBILITY.md)

## 启动与测试

以下命令在仓库根目录运行。Windows 使用项目内的 Python，Linux 和 macOS 可将解释器路径替换为 `.venv/bin/python`。

~~~powershell
# 保留的入口
.\.venv\Scripts\python.exe grasp.py
.\.venv\Scripts\python.exe grasp.py --headless --episodes 10

# 选择机器人和物品
.\.venv\Scripts\python.exe -m robot_grasp.robots.robot_view --robot so101 --item mug

# 定向测试和全量测试
.\.venv\Scripts\python.exe -m unittest tests.test_fast_slip tests.test_mug_support_transfer
.\.venv\Scripts\python.exe -m unittest -v
~~~

原来的 `run.ps1` 继续支持默认演示、`-Classic` 和 `-Headless`。单独运行实验时，把原脚本的文件名去掉扩展名，在前面加对应的包名，用 `python -m` 执行。参数保持原样。测试模块统一加 `tests.` 前缀。

## 源码导航

| 包 | 职责 | 常用模块 |
|---|---|---|
| [core](../robot_grasp/core/) | Panda 基线、逆运动学、材质与弹性抓取 | grasp、lab、material_lab、train_ppo |
| [tactile](../robot_grasp/tactile/) | 搬运、触觉反馈、噪声与延迟 | carry_lab、sensor_lab、train_robust |
| [vision](../robot_grasp/vision/) | RGB-D 识别与单物体抓取 | rgbd、vision_lab |
| [clutter](../robot_grasp/clutter/) | 多物体场景、推拨与联合策略 | clutter_lab、push_grasp、train_joint |
| [exploration](../robot_grasp/exploration/) | 材质风险、主动触觉、探索策略 | collect_risk、train_touch、train_exploration |
| [household](../robot_grasp/household/) | 日用品识别、采样与标定 | household_learning、mug_grasp_samples |
| [mug](../robot_grasp/mug/) | 马克杯部位、穿入与柔顺控制 | mug_policy、mug_thread、mug_flex |
| [robots](../robot_grasp/robots/) | 多机械臂适配、窗口、连续控制和迁移 | robot_bench、robot_view、continuous_transfer |
| [so101](../robot_grasp/so101/) | SO-101 可达性、防滑和杯把接触实验 | fast_slip、mug_upright_gate、mug_support_transfer |

## 结果与资源

[模型库](../model/)保留原来的 MJCF、网格、纹理和许可证。[实验目录](../experiments/)按专题保存配套数据。原来位于仓库根目录的早期实验文件已按用途移入下列目录。

| 目录 | 文件 |
|---|---|
| [weights](../experiments/legacy/weights/) | 决策树、PPO、视觉和风险网络权重 |
| [data](../experiments/legacy/data/) | 采样、训练日志、评测 JSON |
| [reports](../experiments/legacy/reports/) | 可离线打开的 HTML 对比报告 |
| [images](../experiments/legacy/images/) | 早期演示截图 |

历史的传感器先导测试单独保存在 [pilot](../experiments/pilot/)。共享资源路径由 [paths.py](../robot_grasp/paths.py) 定义。命令行显式传给 `--out` 的相对路径仍以执行目录为准。

## 接入旧分支

在合入目录调整前创建的分支时，先同步最新 main。Git 能跟踪许多已移动的文件，但旧分支新增的文件仍需归类。以 SO-101 的新实验为例：

1. 将实验模块放入 `robot_grasp/so101/`，同名测试放入 `tests/`，实验记录和复现说明放入 `experiments/<专题>/`。
2. 使用完整的包导入，例如 `from robot_grasp.robots.continuous_transfer import infer` 和 `from robot_grasp.so101.mug_upright_gate import sample`。同步修改模拟对象的字符串路径、文档命令和报告重放按钮。
3. 从根目录执行定向测试和全量回归。临时复跑请指定独立输出目录，避免覆盖归档数据。
