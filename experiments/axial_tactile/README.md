# v1.0-alpha.59 · 有符号切向承重观测（独立开发实验）

> 合并复核勘误：alpha.58–62 共用的固定档控制在闭合前 180 步爬升至 0.60 N，抬升首步切到 0.95 N。部分冻结协议把内部过渡赋值 0.85 N 写成实际闭合力，原文保留。可从项目根目录执行 `python -m experiments.ordered_tactile.check_drive` 逐步验证双指驱动。


**暂不准入。** 与 alpha.58 的双指法向与开度分类相比，新的有符号垂直切向力可反映承重差；在开发主传感流中，抬升 +400 ms 的 135 g / 155 g 分类达到 48/48，独立高噪声压力流仍错 4/48（含 2 次重判轻）。两次重判轻共享同一几何、种子，只改变摩擦表面，不能视为独立失效。按事先冻结开发闸门停止；不执行留出、不降低夹力、不改变原默认策略。

## 观测定义与验证

每个物理仿真在原始 0.60 N 闭合之后固定 0.95 N，维持原有慢速放置及保护。20 ms 网格采集已解算的各夹爪 pad 接触的局部 wrench；保留所有接触，不按目标物体/桌面 ID 筛选。MuJoCo 接触基的三行转到世界坐标，按 pad 属于 geom[0] 或 geom[1] 取反应力符号，逐接触求垂直切向分量及完整垂直分量后逐爪求和，**先保留正负再求和**。缓存 wrench、frame、腕关节运动学位置对应步前求解时钟，开度对应积分后 2 ms 时钟；不额外 forward。垂直速度、加速度仅用腕位姿后向差分，不输入物体真实运动、质量或桌面载荷。合力/表观重力是候选估计，非真机称重。

两个固定对称 pad、无桌支撑的已知质量校准场景中：
- 135 g：双爪总垂直承重 1.324350 N，理论 1.324350 N。
- 155 g：1.520550 N，理论 1.520550 N。
- 两侧均为向上承重，差 0.1962 N；有极小的慢速下滑（约 1.23 mm/s），仅校验符号和量级，非实际夹力/静止性能。
- 两条完整 SO-101 观察器/原控制配对（共四次额外执行）逐字段完全一致。两个校准场景及四次配对单独统计，不加入训练开发样本。

实际独立新配置 128 个，80 训练 + 48 开发（含原/另一摩擦表面），各 80/80、48/48 严格成功，均零碰撞、零高载（>10 N）、全部释放。留出 240 初态虽已在协议中选定，**实际执行 0 次**。保存逐场景原始时钟、每爪法向/切向/总垂直、腕位置、开度、视觉哈希及结果；两种表面共 64 对，视觉门控和路径均相同。

## 开发结果

相同 300 ms 窗口，同一传感流各特征族共用包；15-NN 训练内标准化，开发主流校准门槛，压力流复用主流模型和门槛。以下每格为“正确推荐轻物数 / 误推荐重物数”，各质量 24 个。全体均有至少 3 个有效包。主流和压力噪声是合成的，不能代表实际传感器精度；压力流对切向/垂直/加速度误差及剪切偏置加倍，独立随机种子，质量和摩擦不参与种子。

| +400 ms 冻结保守门槛 | 法向＋开度 | 加切向＋总垂直 | 再加腕速/加速度 | 再加表观质量 |
|---|---:|---:|---:|---:|
| 理想 | 0 / 0 | 24 / 0 | 24 / 0 | 24 / 0 |
| 主流（40 ms＋缺包＋噪声） | 1 / 0 | 24 / 0 | 23 / 0 | 24 / 0 |
| 压力（同延迟/缺包，高噪声） | 3 / 0 | 22 / 2 | 22 / 2 | 22 / 2 |

+200 ms 已可在理想信号 24/24 正确推荐轻物、零重判轻，但主流保守结果仅 6/0（切向）、8/0（加入运动）；压力流切向 6/0，加入运动 7/2。预注册 +400 ms 双流都有非零新增覆盖且零重判轻的门槛，所有候选均失败；不得事后用 +200 ms 替换门槛或挑选特征。主流 +400 ms 切向普通多数票 48/48；压力流 44/48。无误判主流是开发拟合/校准结果，非独立泛化。

配对承重诊断：+400 ms 的同一几何/种子/表面，24/24 对中 155 g 的切向垂直中位数高于 135 g（理想、主流、压力均如此），主流差中位 0.20398 N，压力 0.20482 N；加入运动后表观质量差约 19.75/20.22 g。说明存在额外测量信息，但实际跨初态的绝对水平仍重叠。两次切向压力误判均为同一个 46×46×48 mm 盒子、种子 9161000、155 g、原/1.10 表面；合力约 1.445/1.451 N，表观质量 139.46/140.00 g。该压力噪声在匹配表面上共享，因此不能认为是两个独立反例。没有根据这些反例再调阈值。

下一步：以已知开爪接近阶段的 pad 空载读数做因果零偏校准，检查其时间漂移与受力前接触干扰；在固定 0.95 N 及新开发种子/几何上比较直接垂直合力/表观质量的保守阈值、定量不确定性与近邻特征。保留无证据回退，禁止目标物真值、强制空载或从未来减偏；若预先声明的压力门槛通过，再进行独立 12 种子 × 5 几何 × 2 质量 × 2 表面留出。当前没有发出实际降档命令，固定档成功不代表中途降档安全。

## 复现

在项目根、Linux/MuJoCo 4.1.0/numpy 2.5.5，EGL 无窗口，结果写临时目录以免覆盖归档：

```bash
python -m unittest tests.test_axial_tactile tests.test_rigid_drive tests.test_surface_drive tests.test_tactile_timing
python -m experiments.axial_tactile.verify
sha256sum -c experiments/axial_tactile/frozen.sha256
ROOT=__pycache__/axial_tactile
python -m robot_grasp.so101.axial_tactile smoke --root "$ROOT"
python -m robot_grasp.so101.axial_tactile collect --split train --root "$ROOT"
python -m robot_grasp.so101.axial_tactile collect --split dev --root "$ROOT"
python -m experiments.axial_tactile.verify --compact train --root "$ROOT"
python -m experiments.axial_tactile.verify --compact dev --root "$ROOT"
python -m robot_grasp.so101.axial_tactile freeze --root "$ROOT"
python -m experiments.axial_tactile.verify --write-match --root "$ROOT"
```

归档可直接精确重建模型、校准、摘要及配对统计。原始数据按种子压缩保留。固定主线 5d7bdfc，上一轮独立结果见 [alpha.58](https://github.com/lhh010/robot-grasp-sim/tree/v10-alpha58-ordered-tactile/experiments/ordered_tactile)。留出入口强制检查开发闸门；本轮 gate=[] 时拒绝执行。更多约束见 [协议](PROTOCOL.md)。

## 回归验证

7 项新增、19/19 定向通过。基线同 SHA 5d7bdfc 的 [alpha.58 基线日志](https://github.com/lhh010/robot-grasp-sim/blob/v10-alpha58-ordered-tactile/experiments/ordered_tactile/tests/base.log) 711 项、710 通过；本轮完整 718 项、717 通过。唯一失败是同一历史 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，错误详情逐字一致（55/120 个元素，最大绝对差 0.00401751）。未改变该测试或容差，无新增失败，但全量并非全绿。详见 [完整回归](tests/full.log) 与 [定向回归](tests/focused.log)。
