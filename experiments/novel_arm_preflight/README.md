# v0.77 · R5 双臂候选映射与低物体桌面间隙

[固定协议](PROTOCOL.md) · [开发组](dev/summary.json) · [独立留出](holdout/summary.json)

上一轮用深度图得到候选方向与名义开口，本轮验证这能否直接带入实际模拟机械臂。
固定使用 v0.76 无类别深度候选，新增几何身份与种子，不改旧 v0.20、默认策略或权重。
因主线未合并 v0.76，只移入其原样的必要深度模块（固定提交
[7da847c8](https://github.com/lhh010/robot-grasp-sim/blob/7da847c8dae6ae6667e615df2608aa66c4da4352/robot_grasp/vision/novel_depth_proposals.py)，
blob `31f928ccb1f81fac9f0b6a810a500c2ea0607619`），没有复制旧实验归档。

## 方法

4 开发身份、5 留出身份（均为长方体，尺寸同前轮各身份不同）。
无机器人、无时间推进的标定相机渲染，产生同一组两个视觉候选供两臂使用。
另编译真实项目机械臂模型与对应物体、桌面，在独立 scratch MjData 上使用
原始 `robot_bench.Trial.plan` 的 approach/lower 两段，TCP 为视觉顶部的一半。
SO-101 是项目的 parallel80 模拟夹爪，不是原厂非对称夹爪。

宽度通过后才尝试 IK；按照请求开口将两指 qpos 对称设置，**并非真实闭环执行**。
以编译后手指碰撞盒的投影包络计算沿夹持方向的实际开口，比较真实物品跨度加 4mm；
后者仅为评价诊断，不作为候选输入或修改。实际开口也不代表接触压力或夹持稳定。
第一段按实际 home 到 hover 的关节空间插值而非笛卡尔直线。
每 10 个原命令采样（20ms）及首尾点，共 81+54 点/可规划候选；
检查碰撞掩码兼容的运动机器人几何到桌面、物体的签名距离（上限 100mm），
同时独立记录夹指盒到桌面距离。只检查这两段、两类目标对；
排除固定底座，不查自碰、其他障碍、闭合、抬升、搬运或释放，不是连续轨迹保证。
无一步 mj_step，无实际接触、碰撞事件或抓取成功声明。

## 开发与留出

开发 16 场景×2 候选/臂，Panda 宽度通过且 IK 到达 20/32，采样距离非负 20；
SO-101 同 20/32 到达，12 非负，低箱的 8 条路径夹指与桌面穿透。
冻结协议，不调整低箱抓高再进入留出。

独立留出 12 种子 × 5 身份 × 2 候选/臂 = 120 条分配/臂，两个机械臂共享视觉。
12 个独立种子块，非 120 个独立物品。

| 物品（mm） | 每臂宽度/IK通过 | Panda 宽度+采样非穿透 | SO-101 宽度+采样非穿透 |
|---|---:|---:|---:|
| 52×30×20 低箱 | 24/24 | 24/24 | 0/24 |
| 47×35×28 | 24/24 | 24/24 | 24/24 |
| 54×43×44 | 24/24 | 24/24 | 24/24 |
| 46×33×60 | 24/24 | 24/24 | 24/24 |
| 72×65×38 宽箱 | 0/24 | 0/24 | 0/24 |
| 合计 | 96/120 | 96/120 | 72/120 |

两臂各 24 条宽度拒绝；两臂各 96 个名义宽度通过候选全部完成 approach/lower IK，
实际投影夹指盒缝隙均大于该方向真实跨度加 4mm。
相对请求开口，Panda 偏差 −0.00756 至 −0.000077 mm，SO-101 −0.000304 至 −0.000040 mm。
终端 TCP 最大位置误差 Panda 0.0790mm、SO-101 0.0070mm；夹持轴与目标轴绝对内积均 >0.9999999。
按至少一条通过的候选计，Panda 48/60，SO-101 36/60；该数字仍非真实抓取成功率。

## 证实低物体问题来自夹指几何

独立无评分编译几何控制：40mm 名义开口的指盒在 home 时测其手坐标，
刚体变换至理想向下 TCP，不求 IK、不计整机。Panda 指盒最远端在 TCP 下
8.4mm，SO-101 11mm。理想 TCP Z=10mm 时最小盒底距桌面分别 +1.6mm、−1.0mm；
将此独立控制抬高到 15mm 分别 +6.6mm、+4.0mm。

真实留出关节路径（仍只是计算几何）：20mm 高箱给出 10mm 抓高，两臂 24/24
均 IK 成功、宽度通过；Panda 24/24 完整移动几何对桌面最小仍为
+0.744 至 +0.776mm（不是 +1.6mm，其他手指碰撞网格更近）。
SO-101 24/24 在 lower 末端右/左指盒与桌面穿透约 −0.997 至 −0.996mm。
approach 均无所检查对的负距，96 个规划候选对物体也无负距。
这是**可达不等于可执行**及工具不同导致的高度问题，不是高悬停第四关节限位、
抓取策略学习差异或实际碰撞记录。没有把几何抬高控制引入留出策略。

## 复现

Linux 云端 Python 3.12.16、MuJoCo 4.1.0、NumPy 2.5.5。
仓库根执行：

~~~
python -m unittest -v tests.test_novel_arm_preflight
python -m robot_grasp.robots.novel_arm_preflight --split dev --out scratch/v077-dev
python -m robot_grasp.robots.novel_arm_preflight --split holdout --out scratch/v077-holdout
python -m robot_grasp.robots.novel_arm_preflight --read experiments/novel_arm_preflight/dev/rows.json.gz --out scratch/v077-dev-review
python -m robot_grasp.robots.novel_arm_preflight --read experiments/novel_arm_preflight/holdout/rows.json.gz --out scratch/v077-holdout-review
~~~

归档包含每个场景真实几何、固定种子、图像 SHA256 与预测、逐候选开口、
拒绝/IK 情况、两段距离最小值与具体 geom/step、终端状态和独立控制。
两个归档解压重汇总与原 summary 字节一致。原图可按固定种子重渲染，
本轮不另行归档图像；不宣称从摘要重建了完整连续轨迹。

## 决策

下一轮按编译工具下伸量与安全间隙构造 TCP 高度下限，用新身份/种子对比
原顶部一半的策略，验证低箱路径恢复、正常箱不回归和有足够夹指接触高度。
先通过预检，再在仿真中进行抓起、搬运、释放与支撑相对评分；
仍使用实际摩擦，不得用附着或真实物体位姿供策略决策。后续才是训练和迁移。

## 回归验证

新增定向 4/4；全量 300/301（304.368s）。唯一失败
`tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`
在同环境未修改 main 复现相同 55/120 元素、最大绝对差 0.00401751，
未调整容差。[定向日志](tests/focused.log) · [全量日志](tests/full.log) · [原主线复现](tests/pristine.log)。
