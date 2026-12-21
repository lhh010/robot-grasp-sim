# SO-101：改接近角度前先检查可达性

v0.45 的限幅角度修正在两场原本可完成的任务上让 IK（逆运动学）无法求出可达关节姿态。本轮保留原训练和原候选角度，在单独的仿真对象上用**相同的规划器检查全部八段路点**。如果新角度不可达，就用原动作；若两者都不可达，就按原规划器的无动作失败退出。这里不执行额外探路，也不读取执行结果来做决定。

这个检查只能判断原规划器是否能求解路点，**不能保证不碰撞、夹不坏或一定抓得起来**。发布的是独立实验，不启用默认策略。采用 v0.45 的来源代码及测试，不搬运旧评估数据。新对照使用 60 个正常留出场景，并单列已知失败复现以及按规划状态选出的压力样本。具体划分见 [协议](PROTOCOL.md)。

## 复现

从仓库根运行。归档环境 Linux、Python 3.12.16、MuJoCo 4.1.0、NumPy 2.5.5；没有真机测试。

```powershell
.\.venv\Scripts\python.exe -m unittest -v tests.test_yaw_ik_guard tests.test_yaw_residual
.\.venv\Scripts\python.exe -m robot_grasp.so101.yaw_ik_guard --out scratch/yaw_guard_fresh.json
.\.venv\Scripts\python.exe -m experiments.so101_yaw_ik_guard.targeted --out scratch/yaw_guard_targeted.json
.\.venv\Scripts\python.exe -m experiments.so101_yaw_ik_guard.summarize scratch/yaw_guard_fresh.json scratch/yaw_guard_targeted.json
```

## 结果

- **旧回归复现：**原来在同一随机场景失去可达性的球和鸡蛋，检查在接近前就拒绝新角度，退回原动作后都完整放置。
- **60 个常规新场景：**三组各检查 60 个候选，共 180 次，**没有触发回退**。保持修正和加检查完全相同，三组都分别成功 53、53、54 次，碰撞分别为 1、1、0。未改角度的原动作分别成功 54、55、51 次；同批真实 v0.20 固定规则成功 58 次。因没有回退，不能说检查提高了常规场景的成功率。
- **独立的可达性压力诊断：**先只检查 24 个新夹具种子 × 5 种物品，共 120 个候选，找出「新角度不可达、原角度可达」的 2 个案例。它们是同一夹具 5580217 上的瓶子和杯子，回退后均成功且无碰撞；不能当作两个独立夹具，也不能外推压力条件下总体成功率。

归档：`paired_rollouts.json.gz` 保留 600 条常规逐策略记录和 6 条已知失败复现；`targeted_rollouts.json.gz` 保留 120 次规划筛选与 6 条入选样本策略记录。三条路线的动作完全相同时只执行一次并复用该条物理结果，不把它们算成独立物理尝试。该检查适合作为可选兜底，不能替代碰撞或夹坏检查。

### Windows 敏感案例

大版本不变也可能出现平台差异。按 [v0.45 Windows 复跑记录](../REPRODUCIBILITY.md#v045-限幅角度修正)，第 1 组在 5570100、5570108 的杯子新增碰撞。用同一训练数据和相同两例，在本轮 Linux 环境复跑两种动作，四次都是损伤退出，未记录碰撞，不能从 Linux 推断 Windows 的首次碰撞位置。没有将 Windows 两例标作已修复。

下列诊断命令不改动作，会记录首次被原判据计入的碰撞阶段、接触几何体和法向力；可以在发生差异的 Windows 环境运行：

```powershell
.\.venv\Scripts\python.exe -m experiments.so101_yaw_ik_guard.replay_platform_contacts --out scratch/yaw_guard_windows_contacts.json
```

对照 [Linux 记录](linux_platform_contacts.json) 和 [Windows 记录](windows_platform_contacts.json)，Windows 上两个修正动作的首次计入碰撞均发生在放置阶段，接触双方为左右夹爪。两例原动作均未计入碰撞。可达性回退无法识别这类动态接触，暂不启用默认修正。

10 项定向检查通过（5 项本轮、5 项 v0.45 依赖）。Linux 全量 176/177；唯一失败是最新原主线上同环境复现的旧杯把权重断言，最大差 0.00401751。
